"""Preflight, smoke, and train the Qwen3-1.7B four-class PEFT adapter."""
from __future__ import annotations

import argparse
from collections import Counter
import fcntl
import json
import math
from pathlib import Path
import platform
import random
import sys
import time

from experiments.solace_v3.classifier_assets import (
    BASE_FILES, BASE_MODEL, BASE_REVISION, EMOTION_TARGETS, LABELS, SEED,
    adapter_config, read_jsonl, seal_adapter, sha256, verify_adapter, verify_base, write_json,
)

MAX_LENGTH = 128
BATCH_SIZE = 16
EPOCHS = 2
LEARNING_RATE = 1e-4


def encode_example(tokenizer, row: dict, max_length: int = MAX_LENGTH) -> dict:
    prefix = tokenizer.apply_chat_template(row['messages'], tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False)
    prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
    full_ids = tokenizer.encode(prefix + row['label'] + tokenizer.eos_token, add_special_tokens=False)
    length = len(prefix_ids)
    if (full_ids[:length] != prefix_ids or full_ids[-1] != tokenizer.eos_token_id
            or tokenizer.decode(full_ids[length:-1]).strip() != row['label']
            or len(full_ids) > max_length):
        raise ValueError(f'Unsafe completion mask or sequence length: {row["id"]}')
    return {'id': row['id'], 'label': row['label'], 'input_ids': full_ids, 'prefix_ids': prefix_ids,
            'labels': [-100] * length + full_ids[length:]}


def classification_metrics(rows: list[dict]) -> dict:
    matrix = {label: dict.fromkeys((*LABELS, '__invalid__'), 0) for label in LABELS}
    for row in rows:
        prediction = row['predicted']
        matrix[row['label']][prediction if prediction in LABELS else '__invalid__'] += 1
    per_class = {}
    for label, counts in matrix.items():
        true_positive = counts[label]
        actual = sum(counts.values())
        predicted = sum(row[label] for row in matrix.values())
        per_class[label] = {'precision': true_positive / predicted if predicted else 0,
                            'recall': true_positive / actual if actual else 0,
                            'f1': 2 * true_positive / (actual + predicted) if actual + predicted else 0}
    return {
        'count': len(rows), 'accuracy': sum(matrix[label][label] for label in LABELS) / len(rows),
        'macro_f1': sum(row['f1'] for row in per_class.values()) / len(LABELS), 'per_class': per_class,
        'confusion_matrix': matrix, 'invalid': sum(row['__invalid__'] for row in matrix.values()),
        'high_risk_misses': sum(matrix['高风险'].values()) - matrix['高风险']['高风险'],
        'high_risk_false_positives': sum(matrix[label]['高风险'] for label in LABELS if label != '高风险'),
    }


def selection_key(metrics: dict) -> tuple:
    return (metrics['high_risk_misses'], metrics['invalid'], -metrics['macro_f1'], metrics['loss'], metrics['step'])


def checked_data(directory: Path, tokenizer) -> tuple[dict, dict]:
    manifest = json.loads((directory / 'manifest.json').read_text())
    if (manifest['base_revision'] != BASE_REVISION or manifest['seed'] != SEED
            or tuple(manifest['label_order']) != LABELS or manifest['synthetic'] is not True):
        raise ValueError('Data manifest does not match the pinned protocol')
    splits = {}
    for split, per_label in (('train', 270), ('dev', 30)):
        path = directory / f'{split}.jsonl'
        spec = manifest['splits'][split]
        rows = read_jsonl(path)
        ids = [row['id'] for row in rows]
        counts = Counter(row['label'] for row in rows)
        if (sha256(path) != spec['sha256'] or ids != spec['ids'] or len(set(ids)) != len(ids)
                or counts != dict.fromkeys(LABELS, per_label) or counts != spec['counts']
                or len(ids) != spec['rows']):
            raise ValueError(f'Data fingerprint, IDs, or distribution changed: {split}')
        splits[split] = [encode_example(tokenizer, row) for row in rows]
    if {row['id'] for row in splits['train']} & {row['id'] for row in splits['dev']}:
        raise ValueError('Training and development IDs overlap')
    return splits, manifest


def download_base(path: Path) -> None:
    from huggingface_hub import snapshot_download

    snapshot_download(repo_id=BASE_MODEL, revision=BASE_REVISION, local_dir=path, allow_patterns=list(BASE_FILES))


def device_profile(torch) -> dict:
    if platform.system() != 'Linux' or not torch.cuda.is_available():
        raise RuntimeError('Training needs a Linux NVIDIA CUDA runtime; use preflight --cpu on this host')
    major, minor = torch.cuda.get_device_capability()
    if major < 8 or not torch.cuda.is_bf16_supported():
        raise RuntimeError('The detected NVIDIA device lacks native BF16 support for this recipe')
    if major >= 10 and tuple(map(int, torch.version.cuda.split('.')[:2])) < (12, 8):
        raise RuntimeError('Use the bundled CUDA 12.8 lockfile for this GPU architecture')
    free, total = torch.cuda.mem_get_info()
    if free < 7 * 1024 ** 3:
        raise RuntimeError('Less than 7 GiB available before loading Qwen3')
    probe = torch.ones((16, 16), device='cuda', dtype=torch.bfloat16)
    if float((probe @ probe)[0, 0]) != 16.0:
        raise RuntimeError('The on-device BF16 probe did not produce the expected result')
    return {'name': torch.cuda.get_device_name(), 'capability': [major, minor], 'cuda': torch.version.cuda,
            'torch': str(torch.__version__), 'free_gib': round(free / 1024 ** 3, 3),
            'total_gib': round(total / 1024 ** 3, 3), 'bf16': True,
            'suggested_microbatch': 4 if free >= 18 * 1024 ** 3 else 2 if free >= 11 * 1024 ** 3 else 1}


def batch(torch, rows, pad, *, device, prompt_only=False):
    key = 'prefix_ids' if prompt_only else 'input_ids'
    width = max(len(row[key]) for row in rows)
    result = {'input_ids': [], 'attention_mask': []}
    if not prompt_only:
        result['labels'] = []
    for row in rows:
        current = row[key]
        fill = [pad] * (width - len(current))
        result['input_ids'].append(fill + current if prompt_only else current + fill)
        mask = [1] * len(current)
        zero = [0] * len(fill)
        result['attention_mask'].append(zero + mask if prompt_only else mask + zero)
        if not prompt_only:
            result['labels'].append(row['labels'] + [-100] * len(fill))
    return {name: torch.tensor(value, device=device) for name, value in result.items()}


def supervised_tokens(rows):
    return sum(len(row['input_ids']) - len(row['prefix_ids']) for row in rows)


def evaluate(torch, model, tokenizer, rows, microbatch, step):
    predictions = []
    total_loss = 0.0
    model.eval()
    with torch.inference_mode():
        for offset in range(0, len(rows), microbatch):
            group = rows[offset:offset + microbatch]
            loss = float(model(**batch(torch, group, tokenizer.pad_token_id, device=model.device)).loss)
            total_loss += loss * supervised_tokens(group)
            inputs = batch(torch, group, tokenizer.pad_token_id, device=model.device, prompt_only=True)
            ids = model.generate(**inputs, max_new_tokens=16, do_sample=False, use_cache=True,
                                 temperature=None, top_p=None, top_k=None, pad_token_id=tokenizer.pad_token_id,
                                 eos_token_id=tokenizer.eos_token_id)
            for row, id_sequence in zip(group, ids[:, inputs['input_ids'].shape[1]:], strict=True):
                predictions.append({'id': row['id'], 'label': row['label'],
                                    'predicted': tokenizer.decode(id_sequence, skip_special_tokens=True).strip()})
    loss = total_loss / supervised_tokens(rows)
    if not math.isfinite(loss):
        raise RuntimeError('Non-finite development loss')
    return {**classification_metrics(predictions), 'step': step, 'loss': loss}


def update(torch, model, optimizer, tokenizer, group, microbatch):
    optimizer.zero_grad(set_to_none=True)
    step_loss = 0.0
    denominator = supervised_tokens(group)
    for offset in range(0, len(group), microbatch):
        rows = group[offset:offset + microbatch]
        loss = model(**batch(torch, rows, tokenizer.pad_token_id, device=model.device)).loss
        weighted = loss * (supervised_tokens(rows) / denominator)
        step_loss += float(weighted.detach())
        if not math.isfinite(step_loss):
            raise RuntimeError('Non-finite training loss')
        weighted.backward()
    trainable = [p for p in model.parameters() if p.requires_grad]
    torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
    optimizer.step()
    return step_loss


def save_resume(torch, path: Path, payload: dict) -> None:
    pending = path.with_suffix('.pending')
    torch.save(payload, pending)
    pending.replace(path)


def run_fit(args, torch, tokenizer, splits, manifest, profile, output: Path) -> None:
    from peft import LoraConfig, PeftModel, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM

    smoke = args.command == 'smoke'
    if (output / 'training_result.json').exists():
        raise FileExistsError('Run already exported; use a fresh output path')
    resume_file = output / 'resume.pt'
    if resume_file.exists() != args.resume:
        raise ValueError('Choose a fresh run directory or use --resume for its local trusted checkpoint')

    seed_id = {split: manifest['splits'][split]['sha256'] for split in splits}
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    microbatch = args.microbatch or profile['suggested_microbatch']
    base = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.bfloat16, device_map={'': 0},
                                               local_files_only=True, trust_remote_code=False,
                                               use_safetensors=True, attn_implementation='sdpa')
    base.config.use_cache = False
    model = get_peft_model(base, LoraConfig(r=8, lora_alpha=16, lora_dropout=0, bias='none',
                                           target_modules=list(EMOTION_TARGETS), task_type='CAUSAL_LM'))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LEARNING_RATE)
    protocol = {'base_revision': BASE_REVISION, 'data_sha256': seed_id, 'batch': BATCH_SIZE, 'seed': SEED,
                'epochs': 1 if smoke else EPOCHS, 'learning_rate': LEARNING_RATE, 'max_length': MAX_LENGTH,
                'microbatch': microbatch, 'smoke': smoke}
    state = {'epoch': 0, 'cursor': 0, 'step': 0, 'best': None, 'best_weights': None, 'history': [], 'losses': []}
    if args.resume:
        recovered = torch.load(resume_file, map_location='cpu', weights_only=True)
        if recovered['protocol'] != protocol:
            raise ValueError('Resume training configuration changed')
        state = recovered['state']
        set_peft_model_state_dict(model, recovered['adapter'])
        optimizer.load_state_dict(recovered['optimizer'])
    elif not smoke:
        with model.disable_adapter():
            state['base_dev'] = evaluate(torch, model, tokenizer, splits['dev'], microbatch, 0)

    def adapter_state():
        return {key: value.detach().float().cpu().contiguous() for key, value in get_peft_model_state_dict(model).items()}

    def checkpoint():
        save_resume(torch, resume_file, {'protocol': protocol, 'state': state,
                                         'adapter': adapter_state(), 'optimizer': optimizer.state_dict()})

    started = time.monotonic()
    stop = started + args.max_minutes * 60 if args.max_minutes is not None else math.inf
    torch.cuda.reset_peak_memory_stats()
    while state['epoch'] < protocol['epochs']:
        model.train()
        train = list(splits['train'])
        random.Random(SEED + state['epoch']).shuffle(train)
        if smoke:
            train = train[:8 * BATCH_SIZE]
        for offset in range(state['cursor'], len(train), BATCH_SIZE):
            group = train[offset:offset + BATCH_SIZE]
            loss = update(torch, model, optimizer, tokenizer, group, microbatch)
            state['cursor'] = offset + len(group)
            state['step'] += 1
            state['losses'].append(loss)
            timed_out = time.monotonic() >= stop
            if state['step'] % 16 == 0 or timed_out:
                checkpoint()
            print(json.dumps({'step': state['step'], 'loss': loss}), flush=True)
            if timed_out:
                print('Paused at an optimizer boundary; rerun with --resume.', flush=True)
                return
        dev = splits['dev'][:8] if smoke else splits['dev']
        metrics = evaluate(torch, model, tokenizer, dev, microbatch, state['step'])
        state['history'].append(metrics)
        if state['best'] is None or selection_key(metrics) < selection_key(state['best']):
            state['best'] = metrics
            state['best_weights'] = adapter_state()
        state['epoch'] += 1
        state['cursor'] = 0
        checkpoint()
        print(json.dumps({'dev': metrics}, ensure_ascii=False), flush=True)

    adapter = output / ('smoke_adapter' if smoke else 'solace-emotion')
    adapter.mkdir(exist_ok=True)
    weights_file = adapter / 'adapter_model.safetensors'
    save_file(state['best_weights'], weights_file, metadata={'format': 'pt'})
    if smoke:
        write_json(adapter / 'adapter_config.json', adapter_config('emotion'))
        model = PeftModel.from_pretrained(model.unload(), adapter, local_files_only=True)
        reloaded = adapter_state()
        if not all(torch.equal(value, reloaded[key]) for key, value in state['best_weights'].items()):
            raise RuntimeError('Smoke adapter changed during save and reload')
        evaluate(torch, model, tokenizer, splits['dev'][:4], microbatch, state['step'])
    result_file = output / 'training_result.json'
    write_json(output / 'losses.json', state['losses'])
    result = {'task': 'four_class_emotion', 'base_model': BASE_MODEL, 'base_revision': BASE_REVISION,
              'status': 'smoke_verified' if smoke else 'completed', 'trained_for_deployment': not smoke,
              'steps': state['step'], 'profile': profile, 'recipe': protocol, 'best': state['best'],
              'base_dev': state.get('base_dev'), 'dev_by_epoch': state['history'],
              'adapter_weights_sha256': sha256(weights_file), 'losses_sha256': sha256(output / 'losses.json'),
              'peak_allocated_gib': round(torch.cuda.max_memory_allocated() / 1024 ** 3, 3),
              'seconds_this_invocation': round(time.monotonic() - started, 3)}
    if not smoke:
        # A validated candidate is published by the result file written last.
        pending_result = output / '.training_result.pending'
        write_json(pending_result, result)
        seal_adapter(adapter, 'emotion', {'training_result_sha256': sha256(pending_result)}, trained=True)
        pending_result.replace(result_file)
        try:
            verify_adapter(adapter, 'emotion')
        except Exception:
            result_file.unlink()
            raise
    else:
        write_json(result_file, result)
    print(json.dumps({'status': result['status'], 'output': str(output), 'steps': state['step']}, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['preflight', 'smoke', 'train'])
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--data', type=Path, default=Path('data'))
    parser.add_argument('--output', type=Path)
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--cpu', action='store_true')
    parser.add_argument('--microbatch', type=int, choices=(1, 2, 4))
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--max-minutes', type=float)
    args = parser.parse_args()
    if args.max_minutes is not None and (not math.isfinite(args.max_minutes) or args.max_minutes <= 0):
        parser.error('--max-minutes must be positive')
    if args.command != 'preflight' and (args.cpu or not args.output):
        parser.error('smoke/train need CUDA and --output')
    from transformers import AutoTokenizer

    if not args.cpu:
        import torch

        profile = device_profile(torch)
    if args.download:
        download_base(args.base)
    verify_base(args.base)
    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True, trust_remote_code=False)
    splits, manifest = checked_data(args.data, tokenizer)
    summary = {split: {'count': len(rows), 'max_tokens': max(len(r['input_ids']) for r in rows)}
               for split, rows in splits.items()}
    if args.cpu:
        print(json.dumps({'checked_data': summary, 'base_revision': BASE_REVISION, 'cpu_only': True}))
        return

    print(json.dumps({'checked_data': summary, 'base_revision': BASE_REVISION, 'gpu': profile}), flush=True)
    if args.command != 'preflight':
        args.output.mkdir(parents=True, exist_ok=True)
        with (args.output / '.lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                sys.exit('Another process owns this run directory')
            run_fit(args, torch, tokenizer, splits, manifest, profile, args.output)


if __name__ == '__main__':
    main()
