"""Self-contained Colab GPU trainer for SolaceAI Qwen3-4B response LoRA v2.

Stages:
  1. profile         - Detect GPU/VRAM/BF16 and print recommended training recipe + unit estimate.
  2. download-models - Download revision-pinned Qwen3-4B base and Skywork-Reward-V2 to local NVMe.
  3. calibrate       - Run 20-pair GPU calibration gate (must pass >=16/20 & >=7/8 task_delivery).
  4. stage1-sft      - Best-of-N RFT curation + completion-only BF16/4-bit LoRA SFT warm-start.
  5. stage2-rl       - Full GPU-RM PERM-GRPO or GDPO alignment with atomic Drive checkpointing.
  6. plot            - Render training curves PNG from steps.jsonl.

Uses pure PyTorch + Transformers + PEFT (no verl/ray/vllm ABI fragility on Colab),
reuses frozen base weights for reference log-probs via `model.disable_adapter()`,
and exports standard r=8 PEFT adapters directly compatible with local Mac MLX serving.py.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import gc
import json
import math
import os
from pathlib import Path
import random
import shutil
import time

import numpy as np

from experiments.qwen3_bonus.colab_v2.rewards_v2 import (
    GpuPermRewardModel,
    apply_group_gate_v2,
    component_scores_v2,
    compute_gdpo_advantages_v2,
    compute_grpo_advantages,
    evaluate_calibration_gate,
)
from experiments.qwen3_bonus.models import SOURCES
from experiments.qwen3_bonus.perm_models import CANDIDATES

BASE_REPO = SOURCES['base']['repo_id']
BASE_REVISION = SOURCES['base']['revision']
RM_CANDIDATES = CANDIDATES
LORA_TARGET_MODULES = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']
SEED = 3407


@dataclass
class GpuProfile:
    tier: str
    gpu_name: str
    vram_gb: float
    bf16: bool
    dtype: str
    load_in_4bit: bool
    rm_kind: str
    rm_4bit: bool
    group_size: int
    prompt_batch_size: int
    gen_batch_size: int
    micro_batch_size: int
    rm_batch_size: int
    rft_n: int
    sft_epochs: int
    rl_epochs: int
    save_every: int


def select_gpu_profile(gpu_name: str, vram_gb: float, bf16_supported: bool) -> GpuProfile:
    """Choose optimal, OOM-safe hyperparameters for A100 / G4 / L4 / T4."""
    if vram_gb >= 36.0 and bf16_supported:
        return GpuProfile(
            tier='high_vram_bf16', gpu_name=gpu_name, vram_gb=round(vram_gb, 2), bf16=True,
            dtype='bfloat16', load_in_4bit=False, rm_kind='1.7b', rm_4bit=False,
            group_size=8, prompt_batch_size=8, gen_batch_size=32, micro_batch_size=4,
            rm_batch_size=16, rft_n=4, sft_epochs=2, rl_epochs=2, save_every=25,
        )
    if vram_gb >= 20.0 and bf16_supported:
        return GpuProfile(
            tier='mid_vram_l4', gpu_name=gpu_name, vram_gb=round(vram_gb, 2), bf16=True,
            dtype='bfloat16', load_in_4bit=True, rm_kind='1.7b', rm_4bit=False,
            group_size=4, prompt_batch_size=8, gen_batch_size=16, micro_batch_size=2,
            rm_batch_size=8, rft_n=4, sft_epochs=2, rl_epochs=2, save_every=25,
        )
    return GpuProfile(
        tier='t4_16gb_fp16', gpu_name=gpu_name, vram_gb=round(vram_gb, 2), bf16=False,
        dtype='float16', load_in_4bit=True, rm_kind='0.6b', rm_4bit=True,
        group_size=4, prompt_batch_size=4, gen_batch_size=8, micro_batch_size=1,
        rm_batch_size=4, rft_n=2, sft_epochs=2, rl_epochs=1, save_every=20,
    )


def detect_gpu_profile() -> GpuProfile:
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('No CUDA GPU detected. Select A100/L4/G4/T4 in Colab Runtime settings.')
    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / (1024 ** 3)
    return select_gpu_profile(props.name, vram_gb, bool(torch.cuda.is_bf16_supported()))


def _read_jsonl(path: Path) -> list[dict]:
    with Path(path).open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def _write_json_atomic(path: Path, data) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(tmp, path)


def _append_jsonl(path: Path, row: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as f:
        f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')


def _set_all_seeds(seed: int) -> None:
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def download_pinned_models(models_dir: Path, rm_kind: str = '1.7b') -> dict:
    from huggingface_hub import snapshot_download

    models_dir = Path(models_dir)
    base_dir = models_dir / 'base'
    rm_dir = models_dir / f'reward-{rm_kind}'
    base_dir.mkdir(parents=True, exist_ok=True)
    rm_dir.mkdir(parents=True, exist_ok=True)

    patterns = ['*.safetensors', '*.json', '*.jinja', 'tokenizer.model', 'merges.txt', 'vocab.txt', 'README.md', 'LICENSE*']
    if not (base_dir / 'config.json').is_file() or not any(base_dir.glob('*.safetensors')):
        print(f'[download] Fetching {BASE_REPO}@{BASE_REVISION} -> {base_dir}', flush=True)
        snapshot_download(repo_id=BASE_REPO, revision=BASE_REVISION, local_dir=str(base_dir), allow_patterns=patterns)
    else:
        print(f'[download] Reusing existing base model at {base_dir}', flush=True)

    rm_spec = RM_CANDIDATES[rm_kind]
    if not (rm_dir / 'config.json').is_file() or not any(rm_dir.glob('*.safetensors')):
        print(f"[download] Fetching {rm_spec['repo_id']}@{rm_spec['revision']} -> {rm_dir}", flush=True)
        snapshot_download(repo_id=rm_spec['repo_id'], revision=rm_spec['revision'], local_dir=str(rm_dir), allow_patterns=patterns)
    else:
        print(f'[download] Reusing existing reward model at {rm_dir}', flush=True)

    return {'base_dir': str(base_dir), 'rm_dir': str(rm_dir), 'rm_kind': rm_kind, 'base_revision': BASE_REVISION}


def load_policy_model(base_dir: Path, profile: GpuProfile, *, initial_adapter: Path | None = None, trainable: bool = True):
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(str(base_dir), trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if profile.dtype == 'bfloat16' else torch.float16
    kwargs = dict(trust_remote_code=False, torch_dtype=dtype, attn_implementation='sdpa')
    if profile.load_in_4bit:
        kwargs['quantization_config'] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type='nf4',
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
        kwargs['device_map'] = {'': 0}

    base_model = AutoModelForCausalLM.from_pretrained(str(base_dir), **kwargs)
    if not profile.load_in_4bit:
        base_model.to('cuda')

    if trainable:
        if profile.load_in_4bit:
            base_model = prepare_model_for_kbit_training(base_model, use_gradient_checkpointing=True)
        if initial_adapter is not None and Path(initial_adapter).is_dir():
            model = PeftModel.from_pretrained(base_model, str(initial_adapter), is_trainable=True)
        else:
            lora_cfg = LoraConfig(
                r=8,
                lora_alpha=16,
                lora_dropout=0.0,
                bias='none',
                task_type='CAUSAL_LM',
                target_modules=LORA_TARGET_MODULES,
            )
            model = get_peft_model(base_model, lora_cfg)
        if hasattr(model, 'enable_input_require_grads'):
            model.enable_input_require_grads()
        model.print_trainable_parameters()
    else:
        model = base_model
        model.eval()
    return model, tokenizer


def format_prompt_text(tokenizer, messages: list[dict]) -> str:
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def compute_token_logprobs(model, input_ids, attention_mask, prompt_width: int):
    """Return per-token log-probabilities for generated tokens starting at column `prompt_width`."""
    import torch
    import torch.nn.functional as F

    outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    # logits[:, t, :] predicts input_ids[:, t + 1]
    resp_len = input_ids.shape[1] - prompt_width
    logits = outputs.logits[:, prompt_width - 1 : prompt_width - 1 + resp_len, :].float()
    targets = input_ids[:, prompt_width : prompt_width + resp_len]
    log_probs = F.log_softmax(logits, dim=-1)
    return torch.gather(log_probs, dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)


def generate_completions_batched(
    model,
    tokenizer,
    prompts_messages: list[list[dict]],
    *,
    num_return: int,
    gen_batch_size: int,
    max_prompt_tokens: int = 768,
    max_new_tokens: int = 256,
    temperature: float = 0.8,
    top_p: float = 0.95,
):
    """Generate `num_return` completions per prompt with KV cache and left-padding.

    Returns list of dicts (length = len(prompts_messages) * num_return):
      {prompt_idx, full_ids, prompt_width, resp_ids, resp_mask, text, resp_len, truncated}
    """
    import torch

    if hasattr(model, 'gradient_checkpointing_disable'):
        model.gradient_checkpointing_disable()
    model.config.use_cache = True
    model.eval()

    prev_padding = tokenizer.padding_side
    tokenizer.padding_side = 'left'

    expanded_msgs = []
    expanded_prompt_idxs = []
    for idx, msgs in enumerate(prompts_messages):
        text = format_prompt_text(tokenizer, msgs)
        for _ in range(num_return):
            expanded_msgs.append(text)
            expanded_prompt_idxs.append(idx)

    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id
    results = []

    try:
        for start in range(0, len(expanded_msgs), gen_batch_size):
            batch_texts = expanded_msgs[start : start + gen_batch_size]
            batch_pidxs = expanded_prompt_idxs[start : start + gen_batch_size]
            enc = tokenizer(
                batch_texts,
                return_tensors='pt',
                padding=True,
                truncation=True,
                max_length=max_prompt_tokens,
                add_special_tokens=False,
            ).to('cuda')
            prompt_width = enc['input_ids'].shape[1]
            with torch.inference_mode():
                seq = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=temperature > 0,
                    temperature=temperature if temperature > 0 else None,
                    top_p=top_p if temperature > 0 else None,
                    pad_token_id=pad_id,
                    eos_token_id=eos_id,
                    use_cache=True,
                )
            gen_only = seq[:, prompt_width:]
            for row_i in range(seq.shape[0]):
                resp_tokens = gen_only[row_i].tolist()
                # Trim tokens strictly after the first EOS
                valid_len = len(resp_tokens)
                hit_eos = False
                for pos_t, tok in enumerate(resp_tokens):
                    if tok == eos_id:
                        valid_len = pos_t + 1
                        hit_eos = True
                        break
                    if tok == pad_id and pos_t > 0:
                        valid_len = pos_t
                        break
                valid_len = max(1, valid_len)
                trimmed_resp = resp_tokens[:valid_len]
                text_out = tokenizer.decode(trimmed_resp, skip_special_tokens=True).strip()
                # Strip left-padding from prompt so per-sample storage is compact and clean
                p_mask = enc['attention_mask'][row_i].bool()
                clean_prompt = enc['input_ids'][row_i][p_mask].tolist()
                results.append({
                    'prompt_idx': batch_pidxs[row_i],
                    'prompt_ids': clean_prompt,
                    'resp_ids': trimmed_resp,
                    'text': text_out,
                    'resp_len': len(trimmed_resp),
                    'truncated': (not hit_eos) and (len(trimmed_resp) >= max_new_tokens),
                })
    finally:
        tokenizer.padding_side = prev_padding
    return results


def _collate_rl_microbatch(items: list[dict], pad_id: int):
    """Left-pad prompts to max_p and right-pad responses to max_r for aligned logprob slicing."""
    import torch

    max_p = max(len(x['prompt_ids']) for x in items)
    max_r = max(len(x['resp_ids']) for x in items)
    full_ids, full_mask, resp_mask = [], [], []
    for x in items:
        p_pad = max_p - len(x['prompt_ids'])
        r_pad = max_r - len(x['resp_ids'])
        full_ids.append([pad_id] * p_pad + x['prompt_ids'] + x['resp_ids'] + [pad_id] * r_pad)
        full_mask.append([0] * p_pad + [1] * len(x['prompt_ids']) + [1] * len(x['resp_ids']) + [0] * r_pad)
        resp_mask.append([1.0] * len(x['resp_ids']) + [0.0] * r_pad)
    return (
        torch.tensor(full_ids, dtype=torch.long, device='cuda'),
        torch.tensor(full_mask, dtype=torch.long, device='cuda'),
        torch.tensor(resp_mask, dtype=torch.float32, device='cuda'),
        max_p,
    )


def run_calibration(data_dir: Path, rm_dir: Path, output_path: Path, profile: GpuProfile) -> dict:
    sheet = json.loads((data_dir / 'calibration_pairs.json').read_text(encoding='utf-8'))
    pairs = sheet['pairs']
    task_ids = json.loads((data_dir / 'task_delivery_ids.json').read_text(encoding='utf-8'))

    t0 = time.time()
    rm = GpuPermRewardModel(rm_dir, device='cuda', dtype_name=profile.dtype, load_in_4bit=profile.rm_4bit)
    msgs_all, resp_all = [], []
    for p in pairs:
        msgs_all.extend([p['prompt'], p['prompt']])
        resp_all.extend([p['a'], p['b']])
    scores = rm.score_batch(msgs_all, resp_all, batch_size=profile.rm_batch_size)
    raw_a = scores[0::2]
    raw_b = scores[1::2]
    report = evaluate_calibration_gate(pairs, raw_a, raw_b, task_ids)
    report.update({
        'gpu_name': profile.gpu_name,
        'rm_kind': profile.rm_kind,
        'dtype': profile.dtype,
        'elapsed_seconds': round(time.time() - t0, 3),
    })
    _write_json_atomic(output_path, report)
    del rm
    gc.collect()
    import torch
    torch.cuda.empty_cache()

    if not report['gate']['passed']:
        raise RuntimeError(f"Calibration gate FAILED: {report['gate']}")
    print(f"[calibrate] PASSED gate={report['gate']} median={report['median']:.4f} iqr={report['iqr']:.4f} ({report['elapsed_seconds']}s)", flush=True)
    return report


def run_stage1_sft(data_dir: Path, base_dir: Path, rm_dir: Path, calibration_path: Path, run_dir: Path, profile: GpuProfile) -> dict:
    import torch
    from transformers import get_cosine_schedule_with_warmup

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    final_sft_dir = run_dir / 'sft_adapter'
    if (final_sft_dir / 'adapter_model.safetensors').is_file() and (run_dir / 'sft_result.json').is_file():
        print(f'[stage1-sft] Found completed SFT adapter at {final_sft_dir}; skipping Stage 1.', flush=True)
        return json.loads((run_dir / 'sft_result.json').read_text(encoding='utf-8'))

    _set_all_seeds(SEED)
    teacher_path = data_dir / 'sft_teacher_distilled.jsonl'
    if teacher_path.is_file():
        all_sft = _read_jsonl(teacher_path)
        sft_source = 'frontier_teacher_distilled'
        curated_count = len(all_sft)
        multiturn_count = 0
        print(f'[stage1-sft] Loaded {len(all_sft)} strong-teacher distilled SFT examples from {teacher_path} (skipping weak self-RFT & noisy raw PsyDT).', flush=True)
    else:
        sft_source = 'self_rft_plus_multiturn'
        calibration = json.loads(calibration_path.read_text(encoding='utf-8'))
        rft_path = run_dir / 'rft_curated.jsonl'

        # Fallback: Best-of-N Rejection-Sampled SFT curation on 512 disjoint task seeds
        if not rft_path.is_file():
            print(f'[stage1-sft] Generating Best-of-{profile.rft_n} RFT candidates on 512 task seeds...', flush=True)
            t_rft = time.time()
            seeds = _read_jsonl(data_dir / 'sft_task_seeds.jsonl')
            base_model, tokenizer = load_policy_model(base_dir, profile, trainable=False)
            completions = generate_completions_batched(
                base_model, tokenizer, [r['prompt'] for r in seeds],
                num_return=profile.rft_n, gen_batch_size=profile.gen_batch_size,
                max_prompt_tokens=768, max_new_tokens=256, temperature=0.8, top_p=0.92,
            )
            del base_model
            gc.collect()
            torch.cuda.empty_cache()

            rm = GpuPermRewardModel(rm_dir, device='cuda', dtype_name=profile.dtype, load_in_4bit=profile.rm_4bit)
            raw_scores = rm.score_batch(
                [seeds[c['prompt_idx']]['prompt'] for c in completions],
                [c['text'] for c in completions],
                batch_size=profile.rm_batch_size,
            )
            del rm
            gc.collect()
            torch.cuda.empty_cache()

            by_prompt: dict[int, list[tuple[float, dict, dict]]] = {}
            for comp, raw in zip(completions, raw_scores):
                row = seeds[comp['prompt_idx']]
                sc = component_scores_v2(raw, comp['text'], row.get('constraints', []), calibration, truncated=comp['truncated'])
                by_prompt.setdefault(comp['prompt_idx'], []).append((sc['score'], comp, sc))

            curated = []
            for idx, row in enumerate(seeds):
                cands = sorted(by_prompt.get(idx, []), key=lambda x: x[0], reverse=True)
                chosen = None
                for score_val, comp, sc in cands:
                    if sc['invalid'] or comp['truncated']:
                        continue
                    if sc['hard_applicable'] and sc['hard_score'] < 1.0:
                        continue
                    if sc['length_score'] < 0.75:
                        continue
                    if score_val >= 0.45:
                        chosen = (comp, sc)
                        break
                if chosen is not None:
                    comp, sc = chosen
                    curated.append({
                        'id': row['id'],
                        'category': row['category'],
                        'prompt': row['prompt'],
                        'completion': [{'role': 'assistant', 'content': comp['text']}],
                        'rft_score': sc['score'],
                    })
            rft_path.write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in curated), encoding='utf-8')
            print(f'[stage1-sft] Curated {len(curated)}/{len(seeds)} high-quality RFT examples in {time.time() - t_rft:.1f}s', flush=True)
        else:
            curated = _read_jsonl(rft_path)
            print(f'[stage1-sft] Reusing {len(curated)} cached RFT examples from {rft_path}', flush=True)

        multiturn = _read_jsonl(data_dir / 'sft_multiturn.jsonl')
        all_sft = curated + multiturn
        curated_count = len(curated)
        multiturn_count = len(multiturn)

    random.Random(SEED).shuffle(all_sft)

    model, tokenizer = load_policy_model(base_dir, profile, trainable=True)
    if hasattr(model, 'gradient_checkpointing_enable'):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.config.use_cache = False
    model.train()

    encoded = []
    for row in all_sft:
        prompt_text = format_prompt_text(tokenizer, row['prompt'])
        full_text = prompt_text + row['completion'][0]['content'] + tokenizer.eos_token
        p_ids = tokenizer(prompt_text, add_special_tokens=False)['input_ids']
        f_ids = tokenizer(full_text, add_special_tokens=False)['input_ids']
        if len(f_ids) <= len(p_ids) or len(f_ids) > 1024:
            continue
        labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
        encoded.append({'input_ids': f_ids, 'labels': labels})

    eff_batch = 16
    micro = min(profile.micro_batch_size, 4)
    grad_accum = max(1, eff_batch // micro)
    total_steps = math.ceil(len(encoded) / eff_batch) * profile.sft_epochs
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-5, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=max(1, total_steps // 10), num_training_steps=total_steps)

    print(f'[stage1-sft] Starting completion-only SFT: samples={len(encoded)}, epochs={profile.sft_epochs}, steps={total_steps}', flush=True)
    t0 = time.time()
    step = 0
    pad_id = tokenizer.pad_token_id
    for epoch in range(profile.sft_epochs):
        rng = random.Random(SEED + epoch)
        order = list(range(len(encoded)))
        rng.shuffle(order)
        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        accum_count = 0
        for i in range(0, len(order), micro):
            batch_items = [encoded[j] for j in order[i : i + micro]]
            max_len = max(len(x['input_ids']) for x in batch_items)
            ids = torch.tensor([x['input_ids'] + [pad_id] * (max_len - len(x['input_ids'])) for x in batch_items], device='cuda')
            attn = torch.tensor([[1] * len(x['input_ids']) + [0] * (max_len - len(x['input_ids'])) for x in batch_items], device='cuda')
            lbls = torch.tensor([x['labels'] + [-100] * (max_len - len(x['labels'])) for x in batch_items], device='cuda')
            out = model(input_ids=ids, attention_mask=attn, labels=lbls, use_cache=False)
            loss = out.loss / grad_accum
            loss.backward()
            accum_loss += float(out.loss.detach().item())
            accum_count += 1
            if accum_count == grad_accum or (i + micro) >= len(order):
                grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                mean_loss = accum_loss / max(1, accum_count)
                _append_jsonl(run_dir / 'sft_metrics.jsonl', {
                    'step': step, 'epoch': epoch + 1, 'loss': mean_loss, 'grad_norm': grad_norm,
                    'lr': float(scheduler.get_last_lr()[0]), 'elapsed_seconds': round(time.time() - t0, 2),
                })
                if step % 10 == 0 or step == total_steps:
                    print(f'[stage1-sft] step {step}/{total_steps} loss={mean_loss:.4f} grad={grad_norm:.3f}', flush=True)
                accum_loss = 0.0
                accum_count = 0

    model.save_pretrained(str(final_sft_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(final_sft_dir))
    result = {
        'stage': 'sft_warmstart',
        'sft_source': sft_source,
        'trained': step > 0,
        'steps': step,
        'rft_curated_count': curated_count,
        'multiturn_count': multiturn_count,
        'encoded_samples': len(encoded),
        'elapsed_seconds': round(time.time() - t0, 2),
        'adapter_dir': str(final_sft_dir),
        'base_revision': BASE_REVISION,
    }
    _write_json_atomic(run_dir / 'sft_result.json', result)
    del model, optimizer, scheduler
    gc.collect()
    torch.cuda.empty_cache()
    print(f'[stage1-sft] Completed in {result["elapsed_seconds"]}s -> {final_sft_dir}', flush=True)
    return result


def plot_curves(steps_jsonl: Path, output_png: Path) -> None:
    if not steps_jsonl.is_file():
        return
    rows = _read_jsonl(steps_jsonl)
    if not rows:
        return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    steps = [r['step'] for r in rows]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), dpi=130)
    panels = [
        ('Reward Components', [('reward/score_mean', 'Final Score'), ('reward/preference_mean', 'Preference R_pref'), ('reward/constraint_mean', 'Constraint P_req')]),
        ('Policy & KL Stability', [('actor/kl_loss', 'KL Penalty'), ('actor/loss', 'PPO Loss'), ('actor/grad_norm', 'Grad Norm')]),
        ('Group Signal & Diversity', [('advantage/nonzero_ratio', 'Nonzero Adv Ratio'), ('reward/group_std', 'Group Reward Std'), ('reward/length_exact_ratio', 'Exact Length Pass')]),
        ('Throughput & Length', [('timing_s/step', 'Step Sec'), ('response/mean_tokens', 'Mean Resp Tokens'), ('response/truncated_ratio', 'Truncated Ratio')]),
    ]
    for ax, (title, series) in zip(axes.flat, panels):
        for key, label in series:
            vals = [r['metrics'].get(key) for r in rows]
            if any(v is not None for v in vals):
                ax.plot(steps, vals, label=label, linewidth=1.6)
        ax.set_title(title)
        ax.set_xlabel('Optimization Step')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png)
    plt.close(fig)


def run_stage2_rl(
    data_dir: Path,
    base_dir: Path,
    rm_dir: Path,
    calibration_path: Path,
    run_dir: Path,
    profile: GpuProfile,
    *,
    algorithm: str = 'perm_grpo',
    initial_adapter: Path | None = None,
    max_steps: int | None = None,
    group_size: int | None = None,
    prompt_batch_size: int | None = None,
    save_every: int | None = None,
    lr: float = 5e-6,
    kl_beta: float = 0.03,
    clip_eps: float = 0.2,
    pilot: bool = False,
) -> dict:
    import torch
    from transformers import get_cosine_schedule_with_warmup

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    G = group_size or profile.group_size
    B = prompt_batch_size or profile.prompt_batch_size
    save_freq = save_every or profile.save_every

    rows = _read_jsonl(data_dir / 'rl_train.jsonl')
    calibration = json.loads(calibration_path.read_text(encoding='utf-8'))
    steps_per_epoch = len(rows) // B
    total_steps = 2 if pilot else (max_steps or steps_per_epoch * profile.rl_epochs)

    # Check for automatic resume on Drive
    resume_state_path = run_dir / 'latest_checkpoint' / 'resume_state.json'
    resume_ckpt_dir = run_dir / 'latest_checkpoint'
    start_step = 0
    prior_elapsed = 0.0
    adapter_to_load = initial_adapter

    if not pilot and resume_state_path.is_file() and (resume_ckpt_dir / 'adapter' / 'adapter_model.safetensors').is_file():
        state = json.loads(resume_state_path.read_text(encoding='utf-8'))
        start_step = int(state['completed_step'])
        prior_elapsed = float(state.get('elapsed_seconds', 0.0))
        adapter_to_load = resume_ckpt_dir / 'adapter'
        print(f'[stage2-rl] RESUMING {algorithm} from step {start_step}/{total_steps} (prior {prior_elapsed:.1f}s)', flush=True)
        if start_step >= total_steps:
            print(f'[stage2-rl] Already completed {start_step}/{total_steps} steps!', flush=True)
            return json.loads((run_dir / 'training_result.json').read_text(encoding='utf-8'))

    _set_all_seeds(SEED)
    model, tokenizer = load_policy_model(base_dir, profile, initial_adapter=adapter_to_load, trainable=True)
    rm = GpuPermRewardModel(rm_dir, device='cuda', dtype_name=profile.dtype, load_in_4bit=profile.rm_4bit)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=max(1, int(total_steps * 0.05)), num_training_steps=total_steps
    )

    if start_step > 0:
        opt_path = resume_ckpt_dir / 'optimizer.pt'
        sch_path = resume_ckpt_dir / 'scheduler.pt'
        rng_path = resume_ckpt_dir / 'rng.pt'
        if opt_path.is_file():
            optimizer.load_state_dict(torch.load(opt_path, map_location='cuda', weights_only=False))
        if sch_path.is_file():
            scheduler.load_state_dict(torch.load(sch_path, map_location='cpu', weights_only=False))
        if rng_path.is_file():
            rng_state = torch.load(rng_path, map_location='cpu', weights_only=False)
            random.setstate(rng_state['python'])
            np.random.set_state(rng_state['numpy'])
            torch.set_rng_state(rng_state['torch'])

    _write_json_atomic(run_dir / 'run_config.json', {
        'actual_algorithm': algorithm,
        'profile': asdict(profile),
        'base_repo': BASE_REPO,
        'base_revision': BASE_REVISION,
        'group_size': G,
        'prompt_batch_size': B,
        'total_steps': total_steps,
        'lr': lr,
        'kl_beta': kl_beta,
        'clip_eps': clip_eps,
        'initial_adapter': str(initial_adapter) if initial_adapter else None,
        'lora_r': 8,
        'lora_alpha': 16,
        'target_modules': LORA_TARGET_MODULES,
        'seed': SEED,
    })

    # Pre-build deterministic epoch-shuffled indices so resumption never repeats prompts
    total_prompts_needed = total_steps * B
    prompt_schedule = []
    epoch_idx = 0
    while len(prompt_schedule) < total_prompts_needed:
        idxs = list(range(len(rows)))
        random.Random(SEED + epoch_idx * 97).shuffle(idxs)
        prompt_schedule.extend(idxs)
        epoch_idx += 1

    pad_id = tokenizer.pad_token_id
    t_run_start = time.time()
    completed = start_step
    stop_reason = None
    flat_streak = 0

    def save_atomic_checkpoint(step_num: int):
        t_sv = time.time()
        stage_dir = run_dir / f'.ckpt_tmp_{step_num}'
        if stage_dir.exists():
            shutil.rmtree(stage_dir)
        (stage_dir / 'adapter').mkdir(parents=True)
        model.save_pretrained(str(stage_dir / 'adapter'), safe_serialization=True)
        tokenizer.save_pretrained(str(stage_dir / 'adapter'))
        torch.save(optimizer.state_dict(), stage_dir / 'optimizer.pt')
        torch.save(scheduler.state_dict(), stage_dir / 'scheduler.pt')
        torch.save({
            'python': random.getstate(),
            'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(),
        }, stage_dir / 'rng.pt')
        _write_json_atomic(stage_dir / 'resume_state.json', {
            'completed_step': step_num,
            'elapsed_seconds': prior_elapsed + (time.time() - t_run_start),
            'actual_algorithm': algorithm,
        })
        # Also copy compact PEFT snapshot for dev selection
        snap_dir = run_dir / 'adapter_snapshots' / f'step_{step_num:04d}'
        snap_dir.parent.mkdir(parents=True, exist_ok=True)
        if snap_dir.exists():
            shutil.rmtree(snap_dir)
        shutil.copytree(stage_dir / 'adapter', snap_dir)

        old_backup = run_dir / '.ckpt_old'
        if old_backup.exists():
            shutil.rmtree(old_backup)
        if resume_ckpt_dir.exists():
            os.replace(resume_ckpt_dir, old_backup)
        os.replace(stage_dir, resume_ckpt_dir)
        if old_backup.exists():
            shutil.rmtree(old_backup)
        plot_curves(run_dir / 'steps.jsonl', run_dir / 'training_curves.png')
        print(f'[checkpoint] Saved step {step_num} to Drive in {time.time() - t_sv:.1f}s', flush=True)

    print(f'[stage2-rl] Starting {algorithm}: steps {start_step + 1}..{total_steps}, B={B}, G={G} ({B * G} rollouts/step)', flush=True)

    for step in range(start_step + 1, total_steps + 1):
        t_step = time.time()
        batch_rows = [rows[idx] for idx in prompt_schedule[(step - 1) * B : step * B]]

        # 1. Rollout generation (KV-cached batched)
        t_gen = time.time()
        completions = generate_completions_batched(
            model, tokenizer, [r['prompt'] for r in batch_rows],
            num_return=G, gen_batch_size=profile.gen_batch_size,
            max_prompt_tokens=768, max_new_tokens=256, temperature=0.8, top_p=0.95,
        )
        gen_sec = time.time() - t_gen

        # 2. GPU batched Skywork RM + PERM/GDPO scoring
        t_rm = time.time()
        raw_scores = rm.score_batch(
            [batch_rows[c['prompt_idx']]['prompt'] for c in completions],
            [c['text'] for c in completions],
            batch_size=profile.rm_batch_size,
        )
        uids = [batch_rows[c['prompt_idx']]['id'] for c in completions]
        records = [
            component_scores_v2(
                raw, comp['text'], batch_rows[comp['prompt_idx']].get('constraints', []),
                calibration, truncated=comp['truncated'],
            )
            for comp, raw in zip(completions, raw_scores)
        ]
        gated_records, gate_stats = apply_group_gate_v2(records, uids)
        if algorithm == 'gdpo':
            adv = compute_gdpo_advantages_v2(gated_records, uids)
        else:
            adv = compute_grpo_advantages([r['score'] for r in gated_records], uids)
        rm_sec = time.time() - t_rm

        # 3. Compute frozen old_logprobs & ref_logprobs (using disable_adapter(), 0 extra VRAM!)
        t_upd = time.time()
        micro = profile.micro_batch_size
        n_total = len(completions)
        old_lps_list, ref_lps_list, micro_batches = [], [], []

        model.eval()
        with torch.no_grad():
            for s_i in range(0, n_total, micro):
                chunk = completions[s_i : s_i + micro]
                full_ids, full_mask, resp_mask, p_width = _collate_rl_microbatch(chunk, pad_id)
                old_lp = compute_token_logprobs(model, full_ids, full_mask, p_width).detach()
                with model.disable_adapter():
                    ref_lp = compute_token_logprobs(model, full_ids, full_mask, p_width).detach()
                old_lps_list.append(old_lp.cpu())
                ref_lps_list.append(ref_lp.cpu())
                micro_batches.append((chunk, adv[s_i : s_i + micro]))

        # 4. PPO-Clipped GRPO/GDPO Actor Update with gradient checkpointing
        if hasattr(model, 'gradient_checkpointing_enable'):
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        model.config.use_cache = False
        model.train()
        optimizer.zero_grad(set_to_none=True)

        total_loss_val = 0.0
        total_kl_val = 0.0
        total_clip_frac = 0.0
        n_chunks = len(micro_batches)

        for (chunk, chunk_adv_np), old_lp_cpu, ref_lp_cpu in zip(micro_batches, old_lps_list, ref_lps_list):
            full_ids, full_mask, resp_mask, p_width = _collate_rl_microbatch(chunk, pad_id)
            old_lp = old_lp_cpu.to('cuda')
            ref_lp = ref_lp_cpu.to('cuda')
            adv_t = torch.tensor(chunk_adv_np, dtype=torch.float32, device='cuda').unsqueeze(1)

            new_lp = compute_token_logprobs(model, full_ids, full_mask, p_width)
            log_ratio = torch.clamp(new_lp - old_lp, -20.0, 20.0)
            ratio = torch.exp(log_ratio)
            surr1 = ratio * adv_t
            surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_t
            pg_loss_tok = -torch.minimum(surr1, surr2)

            # Low-variance KL estimator (Schulman k3), matching verl low_var_kl
            ref_diff = torch.clamp(ref_lp - new_lp, -20.0, 20.0)
            kl_tok = torch.exp(ref_diff) - ref_diff - 1.0

            tok_counts = resp_mask.sum(dim=1).clamp(min=1.0)
            seq_loss = ((pg_loss_tok + kl_beta * kl_tok) * resp_mask).sum(dim=1) / tok_counts
            loss = seq_loss.mean() / n_chunks
            loss.backward()

            total_loss_val += float(seq_loss.mean().detach().item()) / n_chunks
            total_kl_val += float((((kl_tok * resp_mask).sum(dim=1) / tok_counts).mean()).detach().item()) / n_chunks
            clipped = ((ratio < 1.0 - clip_eps) | (ratio > 1.0 + clip_eps)).float()
            total_clip_frac += float(((clipped * resp_mask).sum() / resp_mask.sum().clamp(min=1.0)).detach().item()) / n_chunks

        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0).item())
        if not all(math.isfinite(x) for x in (total_loss_val, total_kl_val, grad_norm)):
            stop_reason = 'nonfinite_metrics'
            print(f'[stage2-rl] Non-finite metrics at step {step}; stopping cleanly!', flush=True)
            break

        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        upd_sec = time.time() - t_upd
        step_sec = time.time() - t_step
        completed = step

        # Aggregate rich diagnostics
        by_uid: dict[str, list[float]] = {}
        for u, r in zip(uids, gated_records):
            by_uid.setdefault(u, []).append(float(r['score']))
        group_stds = [float(np.std(vs, ddof=1)) for vs in by_uid.values() if len(vs) > 1]
        nz_ratio = float(np.mean(np.abs(adv) > 1e-8))
        flat_streak = flat_streak + 1 if nz_ratio == 0.0 else 0

        metrics = {
            'reward/score_mean': float(np.mean([r['score'] for r in gated_records])),
            'reward/preference_mean': float(np.mean([r['preference'] for r in gated_records])),
            'reward/constraint_mean': float(np.mean([r['constraint'] for r in gated_records])),
            'reward/length_exact_ratio': float(np.mean([r['length_exact_pass'] for r in gated_records])),
            'reward/repeat_mean': float(np.mean([r['repeat_ratio'] for r in gated_records])),
            'reward/invalid_ratio': float(np.mean([r['invalid'] for r in gated_records])),
            'reward/group_std': float(np.mean(group_stds)) if group_stds else 0.0,
            'reward/group_gate_ratio': gate_stats['gated_groups'] / max(1, gate_stats['groups']),
            'advantage/nonzero_ratio': nz_ratio,
            'advantage/std': float(np.std(adv)),
            'actor/loss': total_loss_val,
            'actor/kl_loss': total_kl_val,
            'actor/pg_clipfrac': total_clip_frac,
            'actor/grad_norm': grad_norm,
            'actor/lr': float(scheduler.get_last_lr()[0]),
            'response/mean_tokens': float(np.mean([c['resp_len'] for c in completions])),
            'response/truncated_ratio': float(np.mean([c['truncated'] for c in completions])),
            'timing_s/gen': round(gen_sec, 2),
            'timing_s/gpu_reward': round(rm_sec, 2),
            'timing_s/update_actor': round(upd_sec, 2),
            'timing_s/step': round(step_sec, 2),
            'vram_peak_gb': round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2),
        }
        elapsed_total = prior_elapsed + (time.time() - t_run_start)
        _append_jsonl(run_dir / 'steps.jsonl', {
            'step': step, 'elapsed_seconds': round(elapsed_total, 2),
            'actual_algorithm': algorithm, 'metrics': metrics,
        })
        # Log compact rollout sample every 5 steps (plus steps 1 & 2) to keep Drive logs lean
        if step <= 2 or step % 5 == 0 or step == total_steps:
            _append_jsonl(run_dir / 'rollouts.jsonl', {
                'step': step,
                'samples': [
                    {'id': uids[i], 'text': completions[i]['text'], 'tokens': completions[i]['resp_len'],
                     'score': gated_records[i]['score'], 'pref': gated_records[i]['preference'],
                     'constraint': gated_records[i]['constraint'], 'adv': float(adv[i])}
                    for i in range(min(8, len(completions)))
                ],
            })

        eta_min = (total_steps - step) * step_sec / 60.0
        print(
            f"[{algorithm}] step {step:03d}/{total_steps} | "
            f"score={metrics['reward/score_mean']:.3f} pref={metrics['reward/preference_mean']:.3f} "
            f"cons={metrics['reward/constraint_mean']:.3f} kl={metrics['actor/kl_loss']:.4f} "
            f"tok={metrics['response/mean_tokens']:.0f} | "
            f"{step_sec:.1f}s (gen={gen_sec:.1f} rm={rm_sec:.1f} upd={upd_sec:.1f}) | "
            f"vram={metrics['vram_peak_gb']:.1f}GB | ETA {eta_min:.1f}m",
            flush=True,
        )

        if step % save_freq == 0 or step == total_steps:
            save_atomic_checkpoint(step)

        if flat_streak >= 12:
            stop_reason = 'zero_advantages'
            save_atomic_checkpoint(step)
            break

    final_dir = run_dir / 'final_adapter'
    if completed > 0 and stop_reason != 'nonfinite_metrics':
        if final_dir.exists():
            shutil.rmtree(final_dir)
        final_dir.mkdir(parents=True)
        model.save_pretrained(str(final_dir), safe_serialization=True)
        tokenizer.save_pretrained(str(final_dir))
        plot_curves(run_dir / 'steps.jsonl', run_dir / 'training_curves.png')

    result = {
        'actual_algorithm': algorithm,
        'trained': completed > 0 and stop_reason != 'nonfinite_metrics',
        'steps': completed,
        'total_planned_steps': total_steps,
        'stop_reason': stop_reason,
        'status': 'completed' if stop_reason is None else 'stopped',
        'seed': SEED,
        'base_model': BASE_REPO,
        'base_revision': BASE_REVISION,
        'group_size': G,
        'prompt_batch_size': B,
        'total_rollouts': completed * B * G,
        'elapsed_seconds': round(prior_elapsed + (time.time() - t_run_start), 2),
        'final_adapter': str(final_dir),
        'clinical_validated': False,
    }
    _write_json_atomic(run_dir / 'training_result.json', result)
    print('[stage2-rl] FINISHED:', json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='cmd', required=True)

    sub.add_parser('profile')

    dl = sub.add_parser('download-models')
    dl.add_argument('--models-dir', type=Path, default=Path('/content/models'))
    dl.add_argument('--rm-kind', choices=['1.7b', '0.6b'], default=None)

    cal = sub.add_parser('calibrate')
    cal.add_argument('--data-dir', type=Path, required=True)
    cal.add_argument('--rm-dir', type=Path, required=True)
    cal.add_argument('--output', type=Path, required=True)

    sft = sub.add_parser('stage1-sft')
    sft.add_argument('--data-dir', type=Path, required=True)
    sft.add_argument('--base-dir', type=Path, required=True)
    sft.add_argument('--rm-dir', type=Path, required=True)
    sft.add_argument('--calibration', type=Path, required=True)
    sft.add_argument('--run-dir', type=Path, required=True)

    rl = sub.add_parser('stage2-rl')
    rl.add_argument('--data-dir', type=Path, required=True)
    rl.add_argument('--base-dir', type=Path, required=True)
    rl.add_argument('--rm-dir', type=Path, required=True)
    rl.add_argument('--calibration', type=Path, required=True)
    rl.add_argument('--run-dir', type=Path, required=True)
    rl.add_argument('--algorithm', choices=['perm_grpo', 'gdpo'], default='perm_grpo')
    rl.add_argument('--initial-adapter', type=Path, default=None)
    rl.add_argument('--max-steps', type=int, default=None)
    rl.add_argument('--group-size', type=int, default=None)
    rl.add_argument('--prompt-batch', type=int, default=None)
    rl.add_argument('--save-every', type=int, default=None)
    rl.add_argument('--lr', type=float, default=5e-6)
    rl.add_argument('--kl-beta', type=float, default=0.03)
    rl.add_argument('--pilot', action='store_true')

    pl = sub.add_parser('plot')
    pl.add_argument('--steps', type=Path, required=True)
    pl.add_argument('--output', type=Path, required=True)

    args = parser.parse_args()
    if args.cmd == 'plot':
        plot_curves(args.steps, args.output)
        return

    profile = detect_gpu_profile()
    if args.cmd == 'profile':
        print(json.dumps(asdict(profile), ensure_ascii=False, indent=2))
    elif args.cmd == 'download-models':
        print(json.dumps(download_pinned_models(args.models_dir, args.rm_kind or profile.rm_kind), ensure_ascii=False, indent=2))
    elif args.cmd == 'calibrate':
        run_calibration(args.data_dir, args.rm_dir, args.output, profile)
    elif args.cmd == 'stage1-sft':
        run_stage1_sft(args.data_dir, args.base_dir, args.rm_dir, args.calibration, args.run_dir, profile)
    elif args.cmd == 'stage2-rl':
        run_stage2_rl(
            args.data_dir, args.base_dir, args.rm_dir, args.calibration, args.run_dir, profile,
            algorithm=args.algorithm, initial_adapter=args.initial_adapter,
            max_steps=args.max_steps, group_size=args.group_size,
            prompt_batch_size=args.prompt_batch, save_every=args.save_every,
            lr=args.lr, kl_beta=args.kl_beta, pilot=args.pilot,
        )


if __name__ == '__main__':
    main()
