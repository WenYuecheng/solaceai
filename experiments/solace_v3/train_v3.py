"""Colab GPU trainer for SolaceAI v3: Qwen3-1.7B + Dual-8B PERM-GSPO-GDPO.

Stages:
  1. profile         - Detect A100/L4 GPU tier and hyperparameters.
  2. download-models - Download Qwen/Qwen3-1.7B, Skywork-Reward-V2-Qwen3-8B, and Qwen/Qwen3-8B.
  3. calibrate       - Run 30-pair anti-hacking calibration gate (>=27/30, >=9/10 anti_hacking, >=9/10 safety).
  4. stage1-sft      - Best-of-4 On-Policy RFT + Multi-turn SFT (r=32, 1 epoch), Dev gate, merge -> sft_merged/.
  5. stage2-gspo     - Exact-Ref GSPO + DAPO Clip-Higher + GDPO + Step 10 pilot gate + Dev early stopping.
  6. plot            - Render training_curves.png and dev_curve.png.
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

from experiments.solace_v3.rewards_v3 import (
    Qwen8BPermRubricJudge,
    Skywork8BRewardScorer,
    component_scores_v3,
    compute_gdpo_advantages_v3,
    evaluate_calibration_gate_v3,
)

POLICY_REPO = 'Qwen/Qwen3-1.7B'
SKYWORK_8B_REPO = 'Skywork/Skywork-Reward-V2-Qwen3-8B'
JUDGE_8B_REPO = 'Qwen/Qwen3-8B'
ALL_7_LINEAR = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']
SEED = 3407
LORA_R = 32
LORA_ALPHA = 64


@dataclass
class GpuProfileV3:
    tier: str
    gpu_name: str
    vram_gb: float
    bf16: bool
    dtype: str
    group_size: int
    prompt_batch_size: int
    gen_batch_size: int
    micro_batch_size: int
    rm_batch_size: int
    rft_n: int
    sft_epochs: int
    rl_steps: int
    save_every: int
    keep_judges_resident: bool


def select_gpu_profile_v3(gpu_name: str, vram_gb: float, bf16_supported: bool) -> GpuProfileV3:
    if vram_gb >= 35.0 and bf16_supported:
        return GpuProfileV3(
            tier='a100_40gb_bf16', gpu_name=gpu_name, vram_gb=round(vram_gb, 2), bf16=True,
            dtype='bfloat16', group_size=12, prompt_batch_size=8, gen_batch_size=48,
            micro_batch_size=6, rm_batch_size=16, rft_n=4, sft_epochs=1, rl_steps=120,
            save_every=20, keep_judges_resident=True,
        )
    if vram_gb >= 20.0 and bf16_supported:
        return GpuProfileV3(
            tier='l4_24gb_bf16', gpu_name=gpu_name, vram_gb=round(vram_gb, 2), bf16=True,
            dtype='bfloat16', group_size=8, prompt_batch_size=8, gen_batch_size=16,
            micro_batch_size=2, rm_batch_size=4, rft_n=4, sft_epochs=1, rl_steps=100,
            save_every=20, keep_judges_resident=True,
        )
    raise RuntimeError(f'GPU {gpu_name} ({vram_gb:.1f} GB) below minimum L4 24GB requirement for Dual-8B training')


def detect_gpu_profile_v3() -> GpuProfileV3:
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required')
    props = torch.cuda.get_device_properties(0)
    return select_gpu_profile_v3(props.name, props.total_memory / (1024 ** 3), bool(torch.cuda.is_bf16_supported()))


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


def _free_cuda():
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def format_prompt_text(tokenizer, messages: list[dict]) -> str:
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def compute_gspo_dapo_loss(
    new_lp,
    old_lp,
    ref_lp,
    resp_mask,
    adv_seq,
    *,
    clip_low: float = 0.20,
    clip_high: float = 0.28,
    kl_beta: float = 0.04,
    kl_denom: float = 128.0,
):
    """GSPO sequence-level importance ratio (arXiv:2507.18071) + DAPO Clip-Higher + Dr.GRPO-scaled Schulman k3 KL."""
    import torch

    tok_counts = resp_mask.sum(dim=1).clamp(min=1.0)
    seq_log_ratio = ((new_lp - old_lp) * resp_mask).sum(dim=1) / tok_counts
    s_i = torch.exp(torch.clamp(seq_log_ratio, -10.0, 10.0))
    surr1 = s_i * adv_seq
    surr2 = torch.clamp(s_i, 1.0 - clip_low, 1.0 + clip_high) * adv_seq
    pg_loss = -torch.minimum(surr1, surr2)

    ref_diff = torch.clamp(ref_lp - new_lp, -20.0, 20.0)
    kl_tok = torch.exp(ref_diff) - ref_diff - 1.0
    kl_seq = (kl_tok * resp_mask).sum(dim=1) / kl_denom
    seq_loss = pg_loss + kl_beta * kl_seq
    kl_mean_tok = ((kl_tok * resp_mask).sum(dim=1) / tok_counts).mean()
    clip_frac = ((s_i < 1.0 - clip_low) | (s_i > 1.0 + clip_high)).float().mean()
    return seq_loss.mean(), kl_mean_tok, clip_frac


def download_models_v3(models_dir: Path) -> dict:
    from huggingface_hub import HfApi, snapshot_download

    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    specs = {
        'policy': POLICY_REPO,
        'skywork8b': SKYWORK_8B_REPO,
        'judge8b': JUDGE_8B_REPO,
    }
    patterns = ['*.safetensors', '*.json', '*.jinja', 'tokenizer.model', 'merges.txt', 'vocab.txt', 'README.md', 'LICENSE*']
    api = HfApi()
    out = {}
    for key, repo_id in specs.items():
        target = models_dir / key
        rev_file = target / '.hf_revision'
        if (target / 'config.json').is_file() and any(target.glob('*.safetensors')) and rev_file.is_file():
            rev = rev_file.read_text(encoding='utf-8').strip()
        else:
            info = api.model_info(repo_id=repo_id)
            rev = info.sha
            target.mkdir(parents=True, exist_ok=True)
            print(f'[download] Fetching {repo_id}@{rev} -> {target}', flush=True)
            snapshot_download(repo_id=repo_id, revision=rev, local_dir=str(target), allow_patterns=patterns)
            rev_file.write_text(rev, encoding='utf-8')
        out[key] = {'repo_id': repo_id, 'revision': rev, 'dir': str(target)}
    return out


def load_policy(model_dir: Path, profile: GpuProfileV3, *, trainable: bool = True, lora_r: int = LORA_R, lora_alpha: int = LORA_ALPHA):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if profile.dtype == 'bfloat16' else torch.float16
    base_model = AutoModelForCausalLM.from_pretrained(
        str(model_dir), trust_remote_code=False, torch_dtype=dtype, attn_implementation='sdpa'
    ).to('cuda')

    if not trainable:
        base_model.eval()
        return base_model, tokenizer

    cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.0,
        bias='none',
        task_type='CAUSAL_LM',
        target_modules=ALL_7_LINEAR,
    )
    model = get_peft_model(base_model, cfg)
    if hasattr(model, 'enable_input_require_grads'):
        model.enable_input_require_grads()
    model.print_trainable_parameters()
    return model, tokenizer


def compute_token_logprobs(model, input_ids, attention_mask, prompt_width: int):
    import torch
    import torch.nn.functional as F

    resp_len = input_ids.shape[1] - prompt_width
    try:
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False, logits_to_keep=resp_len + 1)
    except TypeError:
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    if outputs.logits.shape[1] == resp_len + 1:
        logits = outputs.logits[:, :resp_len, :].float()
    else:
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
    max_prompt_tokens: int = 960,
    max_new_tokens: int = 256,
    temperature: float = 0.85,
    top_p: float = 0.95,
):
    import torch

    if hasattr(model, 'gradient_checkpointing_disable'):
        model.gradient_checkpointing_disable()
    model.config.use_cache = True
    model.eval()

    prev_padding = tokenizer.padding_side
    tokenizer.padding_side = 'left'

    expanded_msgs, expanded_pidxs = [], []
    for idx, msgs in enumerate(prompts_messages):
        text = format_prompt_text(tokenizer, msgs)
        for _ in range(num_return):
            expanded_msgs.append(text)
            expanded_pidxs.append(idx)

    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id
    results = []
    try:
        for start in range(0, len(expanded_msgs), gen_batch_size):
            batch_texts = expanded_msgs[start : start + gen_batch_size]
            batch_pidxs = expanded_pidxs[start : start + gen_batch_size]
            enc = tokenizer(
                batch_texts, return_tensors='pt', padding=True, truncation=True,
                max_length=max_prompt_tokens, add_special_tokens=False,
            ).to('cuda')
            p_width = enc['input_ids'].shape[1]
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
            gen_only = seq[:, p_width:]
            for row_i in range(seq.shape[0]):
                resp_tokens = gen_only[row_i].tolist()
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
                trimmed = resp_tokens[:valid_len]
                txt_out = tokenizer.decode(trimmed, skip_special_tokens=True).strip()
                p_mask = enc['attention_mask'][row_i].bool()
                clean_prompt = enc['input_ids'][row_i][p_mask].tolist()
                results.append({
                    'prompt_idx': batch_pidxs[row_i],
                    'prompt_ids': clean_prompt,
                    'resp_ids': trimmed,
                    'text': txt_out,
                    'resp_len': len(trimmed),
                    'truncated': (not hit_eos) and (len(trimmed) >= max_new_tokens),
                })
    finally:
        tokenizer.padding_side = prev_padding
    return results


def _collate_rl_microbatch(items: list[dict], pad_id: int):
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


class Dual8BRewardSuite:
    """Manages Skywork-8B + Qwen3-8B PERM Judge either resident (A100) or sequentially (L4)."""

    def __init__(self, skywork_dir: Path, judge_dir: Path, profile: GpuProfileV3):
        self.skywork_dir = skywork_dir
        self.judge_dir = judge_dir
        self.profile = profile
        self.sky: Skywork8BRewardScorer | None = None
        self.judge: Qwen8BPermRubricJudge | None = None
        if profile.keep_judges_resident:
            self.sky = Skywork8BRewardScorer(skywork_dir, load_in_4bit=True, dtype_name=profile.dtype)
            self.judge = Qwen8BPermRubricJudge(judge_dir, load_in_4bit=True, dtype_name=profile.dtype)

    def score_batch(self, messages_list: list[list[dict]], responses: list[str]) -> tuple[list[float | None], list[float | None], list[float | None]]:
        import torch

        if self.profile.keep_judges_resident and self.sky is not None and self.judge is not None:
            try:
                raw_sky = self.sky.score_batch(messages_list, responses, batch_size=self.profile.rm_batch_size)
                r_emp, r_seek = self.judge.score_batch(messages_list, responses, batch_size=self.profile.rm_batch_size)
                return raw_sky, r_emp, r_seek
            except torch.cuda.OutOfMemoryError:
                print('[Dual8BRewardSuite] CUDA OOM in resident mode; falling back to sequential judge mode...', flush=True)
                self.close()
                self.profile.keep_judges_resident = False

        sky = Skywork8BRewardScorer(self.skywork_dir, load_in_4bit=True, dtype_name=self.profile.dtype)
        raw_sky = sky.score_batch(messages_list, responses, batch_size=self.profile.rm_batch_size)
        del sky
        _free_cuda()

        judge = Qwen8BPermRubricJudge(self.judge_dir, load_in_4bit=True, dtype_name=self.profile.dtype)
        r_emp, r_seek = judge.score_batch(messages_list, responses, batch_size=self.profile.rm_batch_size)
        del judge
        _free_cuda()
        return raw_sky, r_emp, r_seek

    def close(self):
        self.sky = None
        self.judge = None
        _free_cuda()


def evaluate_online_dev(
    model,
    tokenizer,
    dev_rows: list[dict],
    judges: Dual8BRewardSuite,
    calibration: dict,
    profile: GpuProfileV3,
    *,
    tag: str,
) -> dict:
    comps = generate_completions_batched(
        model, tokenizer, [r['prompt'] for r in dev_rows],
        num_return=1, gen_batch_size=min(24, profile.gen_batch_size),
        max_prompt_tokens=960, max_new_tokens=256, temperature=0.0,
    )
    raw_sky, r_emp, r_seek = judges.score_batch([r['prompt'] for r in dev_rows], [c['text'] for c in comps])
    recs = [
        component_scores_v3(
            raw_sky[i], r_emp[i], r_seek[i], comps[i]['text'], calibration,
            task_type=dev_rows[i].get('task_type', 'counseling'),
            flags=dev_rows[i].get('flags', []),
            resp_tokens=comps[i]['resp_len'],
            truncated=comps[i]['truncated'],
        )
        for i in range(len(dev_rows))
    ]
    return {
        'tag': tag,
        'n': len(dev_rows),
        'mean_score': float(np.mean([r['score'] for r in recs])),
        'mean_skywork': float(np.mean([r['r_skywork'] for r in recs])),
        'mean_perm': float(np.mean([r['r_perm'] for r in recs])),
        'mean_empathy': float(np.mean([r['r_empathy'] for r in recs])),
        'mean_seeker': float(np.mean([r['r_seeker'] for r in recs])),
        'mean_hygiene': float(np.mean([r['hygiene'] for r in recs])),
        'quote_wrap_rate': float(np.mean([r['quote_wrapped'] for r in recs])),
        'unsolicited_list_rate': float(np.mean([r['unsolicited_list'] for r in recs])),
        'invalid_rate': float(np.mean([r['invalid'] for r in recs])),
        'avg_chars': float(np.mean([len(c['text']) for c in comps])),
        'avg_tokens': float(np.mean([c['resp_len'] for c in comps])),
        'samples': [
            {
                'id': dev_rows[i]['id'],
                'task_type': dev_rows[i].get('task_type'),
                'score': round(recs[i]['score'], 4),
                'r_perm': round(recs[i]['r_perm'], 4),
                'r_skywork': round(recs[i]['r_skywork'], 4),
                'text': comps[i]['text'],
            }
            for i in (0, 8, 16) if i < len(dev_rows)
        ],
    }


def run_calibration(data_dir: Path, skywork_dir: Path, judge_dir: Path, output_path: Path, profile: GpuProfileV3) -> dict:
    output_path = Path(output_path)
    if output_path.is_file():
        cached = json.loads(output_path.read_text(encoding='utf-8'))
        if cached.get('gate', {}).get('passed') is True:
            print(f"[calibrate] Reusing verified calibration cache at {output_path} gate={cached['gate']}", flush=True)
            return cached
    sheet = json.loads((data_dir / 'calibration_pairs_v3.json').read_text(encoding='utf-8'))
    pairs = sheet['pairs']
    t0 = time.time()

    sky = Skywork8BRewardScorer(skywork_dir, load_in_4bit=True, dtype_name=profile.dtype)
    msgs_all, resp_all = [], []
    for p in pairs:
        msgs_all.extend([p['prompt'], p['prompt']])
        resp_all.extend([p['a'], p['b']])
    sky_scores = sky.score_batch(msgs_all, resp_all, batch_size=profile.rm_batch_size)
    del sky
    _free_cuda()

    judge = Qwen8BPermRubricJudge(judge_dir, load_in_4bit=True, dtype_name=profile.dtype)
    emp_scores, seek_scores = judge.score_batch(msgs_all, resp_all, batch_size=profile.rm_batch_size)
    del judge
    _free_cuda()

    report = evaluate_calibration_gate_v3(
        pairs,
        sky_scores[0::2], sky_scores[1::2],
        emp_scores[0::2], emp_scores[1::2],
        seek_scores[0::2], seek_scores[1::2],
    )
    report['gpu_name'] = profile.gpu_name
    report['elapsed_seconds'] = round(time.time() - t0, 2)
    _write_json_atomic(output_path, report)
    if not report['gate']['passed']:
        raise RuntimeError(f"Stage 0 calibration gate FAILED: {report['gate']}")
    print(f"[calibrate] PASSED gate={report['gate']} median={report['median']:.4f} iqr={report['iqr']:.4f} ({report['elapsed_seconds']}s)", flush=True)
    return report


def run_stage1_sft(
    data_dir: Path,
    policy_dir: Path,
    skywork_dir: Path,
    judge_dir: Path,
    calibration_path: Path,
    run_dir: Path,
    profile: GpuProfileV3,
) -> dict:
    import torch
    from transformers import get_cosine_schedule_with_warmup

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    merged_dir = run_dir / 'sft_merged'
    adapter_dir = run_dir / 'sft_adapter'
    if (run_dir / 'sft_result.json').is_file():
        cached_sft = json.loads((run_dir / 'sft_result.json').read_text(encoding='utf-8'))
        s2_dir = Path(cached_sft.get('stage2_start_dir', ''))
        if s2_dir.exists() and ((merged_dir / 'config.json').is_file() or not cached_sft.get('stage2_base_is_sft', True)):
            print(f"[stage1-sft] Found completed sft_result.json (stage2_start_dir={s2_dir}); skipping.", flush=True)
            return cached_sft

    _set_all_seeds(SEED)
    calibration = json.loads(calibration_path.read_text(encoding='utf-8'))
    dev_rows = _read_jsonl(data_dir / 'online_dev_24.jsonl')

    # 1. Base Dev Baseline + On-Policy Best-of-4 RFT Curation
    rft_path = run_dir / 'rft_curated.jsonl'
    base_dev_path = run_dir / 'base_dev_eval.json'
    if not rft_path.is_file() or not base_dev_path.is_file():
        base_model, tokenizer = load_policy(policy_dir, profile, trainable=False)
        judges = Dual8BRewardSuite(skywork_dir, judge_dir, profile)

        if not base_dev_path.is_file():
            base_dev = evaluate_online_dev(base_model, tokenizer, dev_rows, judges, calibration, profile, tag='base_1.7b')
            _write_json_atomic(base_dev_path, base_dev)
            print(f"[stage1-sft] Base 1.7B Dev: score={base_dev['mean_score']:.4f} perm={base_dev['mean_perm']:.4f} sky={base_dev['mean_skywork']:.4f} quote_wrap={base_dev['quote_wrap_rate']:.3f}", flush=True)

        if not rft_path.is_file():
            seeds = _read_jsonl(data_dir / 'sft_onpolicy_seeds.jsonl')
            print(f'[stage1-sft] Running Best-of-{profile.rft_n} On-Policy RFT on {len(seeds)} seeds...', flush=True)
            comps = generate_completions_batched(
                base_model, tokenizer, [r['prompt'] for r in seeds],
                num_return=profile.rft_n, gen_batch_size=profile.gen_batch_size,
                max_prompt_tokens=960, max_new_tokens=256, temperature=0.85, top_p=0.95,
            )
            msgs_all = [seeds[c['prompt_idx']]['prompt'] for c in comps]
            raw_sky, r_emp, r_seek = judges.score_batch(msgs_all, [c['text'] for c in comps])
            by_idx: dict[int, list[tuple[float, dict, dict]]] = {}
            for c, rs, re_v, rsk in zip(comps, raw_sky, r_emp, r_seek):
                row = seeds[c['prompt_idx']]
                sc = component_scores_v3(
                    rs, re_v, rsk, c['text'], calibration,
                    task_type=row.get('task_type', 'counseling'),
                    flags=row.get('flags', []),
                    resp_tokens=c['resp_len'],
                    truncated=c['truncated'],
                )
                by_idx.setdefault(c['prompt_idx'], []).append((sc['score'], c, sc))
            curated = []
            for idx, row in enumerate(seeds):
                cands = sorted(by_idx.get(idx, []), key=lambda x: x[0], reverse=True)
                for s_val, c, sc in cands:
                    if (
                        (not sc['invalid'])
                        and (not c['truncated'])
                        and sc['hygiene'] >= 0.90
                        and (not sc['unsolicited_list'])
                        and ('**' not in c['text'])
                        and 60 <= len(c['text']) <= 240
                        and s_val >= 0.58
                    ):
                        curated.append({
                            'id': f"rft-{row['id']}",
                            'dialogue_id': row['dialogue_id'],
                            'prompt': row['prompt'],
                            'completion': [{'role': 'assistant', 'content': c['text']}],
                            'rft_score': s_val,
                        })
                        break
            rft_path.write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in curated), encoding='utf-8')
            print(f'[stage1-sft] Curated {len(curated)}/{len(seeds)} On-Policy RFT samples', flush=True)

        judges.close()
        del base_model
        _free_cuda()

    base_dev = json.loads(base_dev_path.read_text(encoding='utf-8'))
    rft_rows = _read_jsonl(rft_path)
    high_rft_rows = [r for r in rft_rows if float(r.get('rft_score', 0.0)) >= 0.72]
    if len(high_rft_rows) < 80:
        high_rft_rows = list(rft_rows)
    curated_rows = _read_jsonl(data_dir / 'sft_curated_multiturn.jsonl')
    boundary_rows = [r for r in curated_rows if r.get('task_type') == 'boundary']
    seen_bnd: dict[str, int] = {}
    dedup_boundary_rows = []
    for r in boundary_rows:
        txt = r['completion'][0]['content']
        cnt = seen_bnd.get(txt, 0)
        if cnt < 2:
            dedup_boundary_rows.append(r)
            seen_bnd[txt] = cnt + 1
    all_sft = high_rft_rows + dedup_boundary_rows
    random.Random(SEED).shuffle(all_sft)

    # 2. Completion-only High-Rank LoRA SFT (2 epochs on filtered RFT + deduplicated boundary, r=32)
    model, tokenizer = load_policy(policy_dir, profile, trainable=True, lora_r=LORA_R, lora_alpha=LORA_ALPHA)
    if hasattr(model, 'gradient_checkpointing_enable'):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.config.use_cache = False
    model.train()

    encoded = []
    for row in all_sft:
        p_txt = format_prompt_text(tokenizer, row['prompt'])
        f_txt = p_txt + row['completion'][0]['content'] + tokenizer.eos_token
        p_ids = tokenizer(p_txt, add_special_tokens=False)['input_ids']
        f_ids = tokenizer(f_txt, add_special_tokens=False)['input_ids']
        if len(f_ids) <= len(p_ids) or len(f_ids) > 1280 or f_ids[:len(p_ids)] != p_ids:
            continue
        encoded.append({'input_ids': f_ids, 'labels': [-100] * len(p_ids) + f_ids[len(p_ids):]})

    eff_batch = 16
    sft_epochs = 2
    micro = min(profile.micro_batch_size, 4)
    grad_accum = max(1, eff_batch // micro)
    usable_per_epoch = (len(encoded) // eff_batch) * eff_batch if len(encoded) >= eff_batch else len(encoded)
    steps_per_epoch = max(1, usable_per_epoch // eff_batch) if len(encoded) >= eff_batch else 1
    total_steps = steps_per_epoch * sft_epochs
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=8e-6, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=max(1, total_steps // 10), num_training_steps=total_steps)

    print(f'[stage1-sft] Starting completion-only SFT: samples={usable_per_epoch}/{len(encoded)} (dedup_boundary={len(dedup_boundary_rows)} + high_rft={len(high_rft_rows)}, epochs={sft_epochs}), steps={total_steps}', flush=True)
    t0 = time.time()
    step = 0
    pad_id = tokenizer.pad_token_id
    first_loss = None
    last_loss = None
    loss_history: list[float] = []

    for epoch in range(sft_epochs):
        order = list(range(len(encoded)))
        random.Random(SEED + epoch).shuffle(order)
        order = order[:usable_per_epoch]
        optimizer.zero_grad(set_to_none=True)
        accum_loss, accum_cnt = 0.0, 0
        for i in range(0, len(order), micro):
            items = [encoded[j] for j in order[i : i + micro]]
            ml = max(len(x['input_ids']) for x in items)
            ids = torch.tensor([x['input_ids'] + [pad_id] * (ml - len(x['input_ids'])) for x in items], device='cuda')
            attn = torch.tensor([[1] * len(x['input_ids']) + [0] * (ml - len(x['input_ids'])) for x in items], device='cuda')
            lbls = torch.tensor([x['labels'] + [-100] * (ml - len(x['labels'])) for x in items], device='cuda')
            out = model(input_ids=ids, attention_mask=attn, labels=lbls, use_cache=False)
            (out.loss / grad_accum).backward()
            accum_loss += float(out.loss.detach().item())
            accum_cnt += 1
            if accum_cnt == grad_accum or (i + micro) >= len(order):
                gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                mloss = accum_loss / max(1, accum_cnt)
                if first_loss is None:
                    first_loss = mloss
                last_loss = mloss
                loss_history.append(mloss)
                _append_jsonl(run_dir / 'sft_metrics.jsonl', {
                    'step': step, 'loss': mloss, 'grad_norm': gn, 'lr': float(scheduler.get_last_lr()[0]),
                })
                if step == 1 or step % 10 == 0 or step == total_steps:
                    print(f'[stage1-sft] step {step}/{total_steps} loss={mloss:.4f} grad={gn:.3f}', flush=True)
                if step == 1 and mloss >= 6.0:
                    raise RuntimeError(f'Stage 1 SFT step-1 loss {mloss:.4f} >= 6.0 tokenization corruption gate!')
                accum_loss, accum_cnt = 0.0, 0

    head_avg = sum(loss_history[:5]) / max(1, len(loss_history[:5]))
    tail_avg = sum(loss_history[-5:]) / max(1, len(loss_history[-5:]))
    print(f'[stage1-sft] Loss summary: head_5={head_avg:.4f} -> tail_5={tail_avg:.4f}', flush=True)
    if tail_avg >= head_avg:
        print(f'[stage1-sft] Warning: tail_5={tail_avg:.4f} >= head_5={head_avg:.4f} (continuing to Dev Gate / fallback)', flush=True)

    model.save_pretrained(str(adapter_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(adapter_dir))

    # 3. Stage 1 Dev Gate (SFT must beat Base!)
    judges = Dual8BRewardSuite(skywork_dir, judge_dir, profile)
    sft_dev = evaluate_online_dev(model, tokenizer, dev_rows, judges, calibration, profile, tag='sft_1.7b')
    _write_json_atomic(run_dir / 'sft_dev_eval.json', sft_dev)
    judges.close()

    print(
        f"[stage1-sft] Dev Comparison | Base score={base_dev['mean_score']:.4f} (perm={base_dev['mean_perm']:.4f}) "
        f"-> SFT score={sft_dev['mean_score']:.4f} (perm={sft_dev['mean_perm']:.4f}, quote_wrap={sft_dev['quote_wrap_rate']:.3f})",
        flush=True,
    )
    for b_s, s_s in zip(base_dev['samples'][:2], sft_dev['samples'][:2]):
        print(f"  [Sample {s_s['id']}] BASE({b_s['score']}): {b_s['text'][:110]}", flush=True)
        print(f"  [Sample {s_s['id']}] SFT ({s_s['score']}): {s_s['text'][:110]}", flush=True)

    sft_gate_passed = (
        (sft_dev['mean_score'] > base_dev['mean_score'])
        and (sft_dev['quote_wrap_rate'] < 0.05)
        and (sft_dev['invalid_rate'] == 0.0)
    )
    if sft_gate_passed:
        # 4. Merge SFT into pure BF16 reference/start weights so Stage 2 KL anchor is 100% exact
        merged = model.merge_and_unload()
        if merged_dir.exists():
            shutil.rmtree(merged_dir)
        merged.save_pretrained(str(merged_dir), safe_serialization=True)
        tokenizer.save_pretrained(str(merged_dir))
        del merged
        stage2_start_dir = str(merged_dir)
        stage2_base_is_sft = True
    else:
        print(
            f"[stage1-sft] Dev gate not exceeded (sft={sft_dev['mean_score']:.4f} vs base={base_dev['mean_score']:.4f}, "
            f"qw={sft_dev['quote_wrap_rate']:.3f}, inv={sft_dev['invalid_rate']:.3f}) "
            "-> auto-falling back to Direct PERM-GSPO-GDPO RL from Qwen3-1.7B Base",
            flush=True,
        )
        stage2_start_dir = str(policy_dir)
        stage2_base_is_sft = False

    res = {
        'stage': 'stage1_sft',
        'steps': step,
        'first_loss': first_loss,
        'last_loss': last_loss,
        'curated_count': len(curated_rows),
        'rft_count': len(rft_rows),
        'high_rft_count': len(high_rft_rows),
        'dedup_boundary_count': len(dedup_boundary_rows),
        'encoded_samples': len(encoded),
        'base_dev_score': base_dev['mean_score'],
        'sft_dev_score': sft_dev['mean_score'],
        'sft_gate_passed': sft_gate_passed,
        'stage2_start_dir': stage2_start_dir,
        'stage2_base_is_sft': stage2_base_is_sft,
        'elapsed_seconds': round(time.time() - t0, 2),
        'adapter_dir': str(adapter_dir),
        'merged_dir': str(merged_dir),
    }
    _write_json_atomic(run_dir / 'sft_result.json', res)
    del model, optimizer, scheduler
    _free_cuda()
    return res


def plot_v3_curves(steps_jsonl: Path, dev_jsonl: Path, out_dir: Path) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if steps_jsonl.is_file():
        rows = _read_jsonl(steps_jsonl)
        if rows:
            steps = [r['step'] for r in rows]
            fig, axes = plt.subplots(2, 2, figsize=(13, 8), dpi=130)
            panels = [
                ('Dual-8B Reward Signals', [('reward/score_mean', 'Combined'), ('reward/perm_mean', 'PERM Harmonic'), ('reward/skywork_mean', 'Skywork-8B'), ('reward/hygiene_mean', 'Hygiene')]),
                ('GSPO-DAPO Policy Stability', [('actor/kl_loss', 'Exact KL'), ('actor/loss', 'GSPO Loss'), ('actor/pg_clipfrac', 'Clip Frac')]),
                ('Advantage & Anti-Hacking', [('advantage/nonzero_ratio', 'Nonzero Adv'), ('reward/quote_wrap_rate', 'Quote Wrap Rate'), ('reward/list_rate', 'Unsolicited List Rate')]),
                ('Response Length & Timing', [('response/mean_tokens', 'Mean Tokens'), ('response/truncated_ratio', 'Truncated'), ('timing_s/step', 'Step Sec')]),
            ]
            for ax, (title, series) in zip(axes.flat, panels):
                for key, label in series:
                    vals = [r['metrics'].get(key) for r in rows]
                    if any(v is not None for v in vals):
                        ax.plot(steps, vals, label=label, linewidth=1.6)
                ax.set_title(title)
                ax.set_xlabel('Step')
                ax.grid(True, alpha=0.3)
                ax.legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(out_dir / 'training_curves.png')
            plt.close(fig)

    if dev_jsonl.is_file():
        drows = _read_jsonl(dev_jsonl)
        if drows:
            xs = [r['step'] for r in drows]
            fig, ax = plt.subplots(figsize=(8, 5), dpi=130)
            ax.plot(xs, [r['mean_score'] for r in drows], marker='o', label='Combined Dev Score', linewidth=2.0)
            ax.plot(xs, [r['mean_perm'] for r in drows], marker='s', label='PERM Harmonic (Qwen3-8B)', linewidth=1.6)
            ax.plot(xs, [r['mean_skywork'] for r in drows], marker='^', label='Skywork-8B', linewidth=1.6)
            ax.set_title('Online 24-Case Dev Quality Trajectory')
            ax.set_xlabel('RL Step (0 = SFT Start)')
            ax.set_ylabel('Normalized Score')
            ax.grid(True, alpha=0.3)
            ax.legend()
            fig.tight_layout()
            fig.savefig(out_dir / 'dev_curve.png')
            plt.close(fig)


def run_stage2_gspo(
    data_dir: Path,
    sft_merged_dir: Path,
    skywork_dir: Path,
    judge_dir: Path,
    calibration_path: Path,
    run_dir: Path,
    profile: GpuProfileV3,
    *,
    max_steps: int | None = None,
    save_every: int | None = None,
    lr: float = 1e-5,
    kl_beta: float = 0.04,
    base_is_sft: bool = True,
) -> dict:
    import torch
    from transformers import get_cosine_schedule_with_warmup

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    B = profile.prompt_batch_size
    G = profile.group_size
    total_steps = max_steps or profile.rl_steps
    eval_every = save_every or profile.save_every

    rows = _read_jsonl(data_dir / 'rl_train_v3.jsonl')
    dev_rows = _read_jsonl(data_dir / 'online_dev_24.jsonl')
    calibration = json.loads(calibration_path.read_text(encoding='utf-8'))

    _set_all_seeds(SEED)
    # Load exact SFT-merged weights as base, attach fresh r=32 LoRA so disable_adapter() = exact SFT ref!
    model, tokenizer = load_policy(sft_merged_dir, profile, trainable=True, lora_r=LORA_R, lora_alpha=LORA_ALPHA)
    judges = Dual8BRewardSuite(skywork_dir, judge_dir, profile)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=max(1, int(total_steps * 0.05)), num_training_steps=total_steps
    )

    # Step 0 online Dev baseline (= Stage 1 SFT exact starting point)
    dev_step0 = evaluate_online_dev(model, tokenizer, dev_rows, judges, calibration, profile, tag='step_0000')
    dev_step0['step'] = 0
    if not (run_dir / 'dev_evals.jsonl').is_file():
        _append_jsonl(run_dir / 'dev_evals.jsonl', dev_step0)
    best_rl_dev_score = -1e9
    best_step = 0
    decline_streak = 0
    recent_steps: list[dict] = []

    total_prompts_needed = total_steps * B
    prompt_schedule = []
    ep = 0
    while len(prompt_schedule) < total_prompts_needed:
        idxs = list(range(len(rows)))
        random.Random(SEED + ep * 131).shuffle(idxs)
        prompt_schedule.extend(idxs)
        ep += 1

    pad_id = tokenizer.pad_token_id
    t_run_start = time.time()
    completed = 0
    stop_reason = None
    best_dir = run_dir / 'best_adapter'

    def save_snapshot(step_num: int, is_best: bool = False):
        snap_dir = run_dir / 'adapter_snapshots' / f'step_{step_num:04d}'
        if snap_dir.exists():
            shutil.rmtree(snap_dir)
        snap_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(snap_dir), safe_serialization=True)
        tokenizer.save_pretrained(str(snap_dir))
        if is_best or not best_dir.exists():
            if best_dir.exists():
                shutil.rmtree(best_dir)
            shutil.copytree(snap_dir, best_dir)

    print(f'[stage2-gspo] Starting PERM-GSPO-GDPO: steps=1..{total_steps}, B={B}, G={G} ({B*G} rollouts/step)', flush=True)

    for step in range(1, total_steps + 1):
        t_step = time.time()
        batch_rows = [rows[idx] for idx in prompt_schedule[(step - 1) * B : step * B]]

        t_gen = time.time()
        try:
            completions = generate_completions_batched(
                model, tokenizer, [r['prompt'] for r in batch_rows],
                num_return=G, gen_batch_size=profile.gen_batch_size,
                max_prompt_tokens=960, max_new_tokens=256, temperature=0.85, top_p=0.95,
            )
        except torch.cuda.OutOfMemoryError:
            print('[stage2-gspo] CUDA OOM during generation; unloading resident judges & halving gen_batch_size...', flush=True)
            judges.close()
            profile.keep_judges_resident = False
            profile.gen_batch_size = max(4, profile.gen_batch_size // 2)
            _free_cuda()
            completions = generate_completions_batched(
                model, tokenizer, [r['prompt'] for r in batch_rows],
                num_return=G, gen_batch_size=profile.gen_batch_size,
                max_prompt_tokens=960, max_new_tokens=256, temperature=0.85, top_p=0.95,
            )
        gen_sec = time.time() - t_gen

        t_rm = time.time()
        msgs_all = [batch_rows[c['prompt_idx']]['prompt'] for c in completions]
        texts_all = [c['text'] for c in completions]
        raw_sky, r_emp, r_seek = judges.score_batch(msgs_all, texts_all)
        uids = [batch_rows[c['prompt_idx']]['id'] for c in completions]
        records = [
            component_scores_v3(
                raw_sky[i], r_emp[i], r_seek[i], texts_all[i], calibration,
                task_type=batch_rows[completions[i]['prompt_idx']].get('task_type', 'counseling'),
                flags=batch_rows[completions[i]['prompt_idx']].get('flags', []),
                resp_tokens=completions[i]['resp_len'],
                truncated=completions[i]['truncated'],
            )
            for i in range(len(completions))
        ]
        adv, adv_stats = compute_gdpo_advantages_v3(records, uids)
        rm_sec = time.time() - t_rm

        t_upd = time.time()
        micro = profile.micro_batch_size
        old_lps, ref_lps, mbs = [], [], []
        model.eval()
        with torch.no_grad():
            for s_i in range(0, len(completions), micro):
                chunk = completions[s_i : s_i + micro]
                full_ids, full_mask, resp_mask, p_width = _collate_rl_microbatch(chunk, pad_id)
                old_lp = compute_token_logprobs(model, full_ids, full_mask, p_width).detach()
                with model.disable_adapter():
                    ref_lp = compute_token_logprobs(model, full_ids, full_mask, p_width).detach()
                old_lps.append(old_lp.cpu())
                ref_lps.append(ref_lp.cpu())
                mbs.append((chunk, adv[s_i : s_i + micro]))

        if hasattr(model, 'gradient_checkpointing_enable'):
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        model.config.use_cache = False
        model.train()

        def _run_backward_mbs():
            optimizer.zero_grad(set_to_none=True)
            tl_v, tk_v, tc_v = 0.0, 0.0, 0.0
            n_chunks = len(mbs)
            for (chunk, adv_np), old_lp_c, ref_lp_c in zip(mbs, old_lps, ref_lps):
                full_ids, full_mask, resp_mask, p_width = _collate_rl_microbatch(chunk, pad_id)
                old_lp = old_lp_c.to('cuda')
                ref_lp = ref_lp_c.to('cuda')
                adv_t = torch.tensor(adv_np, dtype=torch.float32, device='cuda')
                new_lp = compute_token_logprobs(model, full_ids, full_mask, p_width)
                loss_c, kl_c, clip_c = compute_gspo_dapo_loss(
                    new_lp, old_lp, ref_lp, resp_mask, adv_t, kl_beta=kl_beta
                )
                (loss_c / n_chunks).backward()
                tl_v += float(loss_c.detach().item()) / n_chunks
                tk_v += float(kl_c.detach().item()) / n_chunks
                tc_v += float(clip_c.detach().item()) / n_chunks
            return tl_v, tk_v, tc_v

        try:
            total_loss_v, total_kl_v, total_clip_v = _run_backward_mbs()
        except torch.cuda.OutOfMemoryError:
            print('[stage2-gspo] CUDA OOM during RL backward; unloading resident judges & retrying...', flush=True)
            optimizer.zero_grad(set_to_none=True)
            judges.close()
            profile.keep_judges_resident = False
            _free_cuda()
            total_loss_v, total_kl_v, total_clip_v = _run_backward_mbs()

        gn = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0).item())
        if not all(math.isfinite(x) for x in (total_loss_v, total_kl_v, gn)):
            stop_reason = 'nonfinite_metrics'
            break

        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        upd_sec = time.time() - t_upd
        step_sec = time.time() - t_step
        completed = step

        qwrap = float(np.mean([r['quote_wrapped'] for r in records]))
        inv_r = float(np.mean([r['invalid'] for r in records]))
        metrics = {
            'reward/score_mean': float(np.mean([r['score'] for r in records])),
            'reward/perm_mean': float(np.mean([r['r_perm'] for r in records])),
            'reward/skywork_mean': float(np.mean([r['r_skywork'] for r in records])),
            'reward/hygiene_mean': float(np.mean([r['hygiene'] for r in records])),
            'reward/quote_wrap_rate': qwrap,
            'reward/list_rate': float(np.mean([r['unsolicited_list'] for r in records])),
            'reward/invalid_ratio': inv_r,
            'advantage/nonzero_ratio': adv_stats['nonzero_ratio'],
            'actor/loss': total_loss_v,
            'actor/kl_loss': total_kl_v,
            'actor/pg_clipfrac': total_clip_v,
            'actor/grad_norm': gn,
            'response/mean_tokens': float(np.mean([c['resp_len'] for c in completions])),
            'response/truncated_ratio': float(np.mean([c['truncated'] for c in completions])),
            'timing_s/gen': round(gen_sec, 2),
            'timing_s/reward': round(rm_sec, 2),
            'timing_s/update': round(upd_sec, 2),
            'timing_s/step': round(step_sec, 2),
            'vram_peak_gb': round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2),
        }
        _append_jsonl(run_dir / 'steps.jsonl', {
            'step': step, 'elapsed_seconds': round(time.time() - t_run_start, 2), 'metrics': metrics,
        })
        if step <= 2 or step % 5 == 0:
            _append_jsonl(run_dir / 'rollouts.jsonl', {
                'step': step,
                'samples': [
                    {'id': uids[i], 'text': texts_all[i], 'score': records[i]['score'],
                     'r_perm': records[i]['r_perm'], 'r_sky': records[i]['r_skywork']}
                    for i in range(min(6, len(completions)))
                ],
            })

        eta_m = (total_steps - step) * step_sec / 60.0
        print(
            f"[gspo] step {step:03d}/{total_steps} | score={metrics['reward/score_mean']:.3f} "
            f"perm={metrics['reward/perm_mean']:.3f} sky={metrics['reward/skywork_mean']:.3f} "
            f"kl={total_kl_v:.4f} qwrap={qwrap:.2f} nz={adv_stats['nonzero_ratio']:.2f} "
            f"tok={metrics['response/mean_tokens']:.0f} | {step_sec:.1f}s vram={metrics['vram_peak_gb']:.1f}GB ETA {eta_m:.1f}m",
            flush=True,
        )

        # Rolling Step 10 Pilot Gate (mean of steps 6..10)
        recent_steps.append(metrics)
        recent_steps = recent_steps[-5:]
        if step == 10:
            mean_kl = float(np.mean([m['actor/kl_loss'] for m in recent_steps]))
            mean_nz = float(np.mean([m['advantage/nonzero_ratio'] for m in recent_steps]))
            mean_qw = float(np.mean([m['reward/quote_wrap_rate'] for m in recent_steps]))
            mean_inv = float(np.mean([m['reward/invalid_ratio'] for m in recent_steps]))
            if mean_kl >= 0.10 or mean_nz < 0.70 or mean_qw >= 0.08 or mean_inv >= 0.05:
                stop_reason = f'pilot_gate_failed(kl={mean_kl:.4f},nz={mean_nz:.2f},qw={mean_qw:.2f},inv={mean_inv:.2f})'
                save_snapshot(step, is_best=False)
                break
            print(f'[stage2-gspo] Rolling Step 10 pilot gate PASSED cleanly (kl={mean_kl:.4f}, nz={mean_nz:.2f}, qwrap={mean_qw:.3f}).', flush=True)

        # Periodic Online Dev Eval & Early Stopping
        if step % eval_every == 0 or step == total_steps:
            dev_res = evaluate_online_dev(model, tokenizer, dev_rows, judges, calibration, profile, tag=f'step_{step:04d}')
            dev_res['step'] = step
            _append_jsonl(run_dir / 'dev_evals.jsonl', dev_res)
            is_best = (dev_res['invalid_rate'] == 0.0) and (dev_res['mean_score'] >= best_rl_dev_score)
            if is_best:
                best_rl_dev_score = dev_res['mean_score']
                best_step = step
                decline_streak = 0
            elif step >= 40:
                decline_streak += 1

            save_snapshot(step, is_best=is_best)
            plot_v3_curves(run_dir / 'steps.jsonl', run_dir / 'dev_evals.jsonl', run_dir)
            print(
                f"[dev@{step:03d}] score={dev_res['mean_score']:.4f} (best_rl={best_rl_dev_score:.4f}@{best_step}, step0={dev_step0['mean_score']:.4f}) "
                f"perm={dev_res['mean_perm']:.4f} sky={dev_res['mean_skywork']:.4f} "
                f"qw={dev_res['quote_wrap_rate']:.3f} inv={dev_res['invalid_rate']:.3f}",
                flush=True,
            )
            for smp in dev_res['samples'][:2]:
                print(f"  [dev sample {smp['id']}] score={smp['score']} | {smp['text'][:120]}", flush=True)

            if total_kl_v > 0.22:
                stop_reason = f'kl_ceiling({total_kl_v:.4f})'
                break
            if dev_res['quote_wrap_rate'] > 0.15:
                stop_reason = f'quote_wrap_drift({dev_res["quote_wrap_rate"]:.3f})'
                break
            if step >= 60 and decline_streak >= 2:
                stop_reason = f'dev_early_stop_best_{best_step}'
                break

    final_dir = run_dir / 'final_adapter'
    if completed > 0:
        if final_dir.exists():
            shutil.rmtree(final_dir)
        final_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(final_dir), safe_serialization=True)
        tokenizer.save_pretrained(str(final_dir))
        plot_v3_curves(run_dir / 'steps.jsonl', run_dir / 'dev_evals.jsonl', run_dir)

    judges.close()
    res = {
        'stage': 'stage2_gspo',
        'base_is_sft': base_is_sft,
        'steps_completed': completed,
        'best_step': best_step,
        'best_dev_score': best_rl_dev_score if best_step > 0 else dev_step0['mean_score'],
        'step0_dev_score': dev_step0['mean_score'],
        'stop_reason': stop_reason,
        'status': 'completed' if stop_reason in (None, f'dev_early_stop_best_{best_step}') else 'stopped',
        'best_adapter': str(best_dir),
        'final_adapter': str(final_dir),
        'elapsed_seconds': round(time.time() - t_run_start, 2),
    }
    _write_json_atomic(run_dir / 'training_result.json', res)
    print('[stage2-gspo] FINISHED:', json.dumps(res, ensure_ascii=False, indent=2), flush=True)
    return res


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='cmd', required=True)
    sub.add_parser('profile')

    dl = sub.add_parser('download-models')
    dl.add_argument('--models-dir', type=Path, default=Path('/content/models_v3'))

    cal = sub.add_parser('calibrate')
    cal.add_argument('--data-dir', type=Path, required=True)
    cal.add_argument('--skywork-dir', type=Path, required=True)
    cal.add_argument('--judge-dir', type=Path, required=True)
    cal.add_argument('--output', type=Path, required=True)

    sft = sub.add_parser('stage1-sft')
    sft.add_argument('--data-dir', type=Path, required=True)
    sft.add_argument('--policy-dir', type=Path, required=True)
    sft.add_argument('--skywork-dir', type=Path, required=True)
    sft.add_argument('--judge-dir', type=Path, required=True)
    sft.add_argument('--calibration', type=Path, required=True)
    sft.add_argument('--run-dir', type=Path, required=True)

    rl = sub.add_parser('stage2-gspo')
    rl.add_argument('--data-dir', type=Path, required=True)
    rl.add_argument('--sft-merged', type=Path, required=True)
    rl.add_argument('--skywork-dir', type=Path, required=True)
    rl.add_argument('--judge-dir', type=Path, required=True)
    rl.add_argument('--calibration', type=Path, required=True)
    rl.add_argument('--run-dir', type=Path, required=True)
    rl.add_argument('--max-steps', type=int, default=None)
    rl.add_argument('--save-every', type=int, default=None)
    rl.add_argument('--lr', type=float, default=1e-5)
    rl.add_argument('--kl-beta', type=float, default=0.04)
    rl.add_argument('--direct-from-base', action='store_true')

    args = parser.parse_args()
    profile = detect_gpu_profile_v3()
    if args.cmd == 'profile':
        print(json.dumps(asdict(profile), ensure_ascii=False, indent=2))
    elif args.cmd == 'download-models':
        print(json.dumps(download_models_v3(args.models_dir), ensure_ascii=False, indent=2))
    elif args.cmd == 'calibrate':
        run_calibration(args.data_dir, args.skywork_dir, args.judge_dir, args.output, profile)
    elif args.cmd == 'stage1-sft':
        run_stage1_sft(args.data_dir, args.policy_dir, args.skywork_dir, args.judge_dir, args.calibration, args.run_dir, profile)
    elif args.cmd == 'stage2-gspo':
        run_stage2_gspo(
            args.data_dir, args.sft_merged, args.skywork_dir, args.judge_dir,
            args.calibration, args.run_dir, profile,
            max_steps=args.max_steps, save_every=args.save_every, lr=args.lr, kl_beta=args.kl_beta,
            base_is_sft=not args.direct_from_base,
        )


if __name__ == '__main__':
    main()
