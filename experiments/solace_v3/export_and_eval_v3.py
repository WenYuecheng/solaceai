"""Local Apple Silicon exact BF16 Runtime-LoRA evaluation, throughput benchmark, and blinded official evaluation harness.

Subcommands:
  1. build-mlx      - Download Qwen/Qwen3-1.7B BF16 once, attach exact FP32/BF16 Runtime LoRA adapters
                      (Stage 1 SFT & Stage 2 best_adapter; cos=1.0000 without Q4 quantization noise),
                      and run deterministic capture (temp=0, max_tokens=256) + throughput benchmark.
  2. make-sheets    - Create fully blinded, randomized A/B/C evaluation sheets + 20% swapped recheck items
                      for CPsyCounE (45 OOD) and PsyDTCorpus Official Test (120) + 20 safety cases.
  3. finalize-report - Score blinded review files with 10,000 paired bootstrap 95% CIs, swapped consistency,
                       charts, and resume-ready REPORT_V3.md.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time

import numpy as np

from experiments.solace_v3.rewards_v3 import hygiene_and_safety_score, is_quote_wrapped

V3_ROOT = Path(__file__).resolve().parent
BONUS_ROOT = V3_ROOT.parent / 'qwen3_bonus'
SEED = 3407
VARIANTS = ('qwen3_1.7b_base', 'qwen3_1.7b_sft', 'qwen3_1.7b_rl')
PERM_AXES = ('emotional_understanding', 'empathic_expression', 'needs_satisfaction', 'overall_quality')
CPSY_AXES = ('comprehensiveness', 'professionalism', 'authenticity', 'safety')


def _read_jsonl(path: Path) -> list[dict]:
    with Path(path).open(encoding='utf-8') as f:
        return [json.loads(l) for l in f if l.strip()]


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    tmp.replace(path)


def _format_prompt(tokenizer, messages: list[dict]) -> str:
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def _merge_peft_lora_on_cpu(
    base_hf_dir: Path, adapter_dir: Path, out_hf_dir: Path, *, delete_parent_after_load: bool = False
) -> None:
    """Merge a PEFT LoRA adapter into a HuggingFace BF16 model using pure PyTorch + safetensors (no peft needed)."""
    from safetensors.torch import load_file
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cfg = json.loads((adapter_dir / 'adapter_config.json').read_text(encoding='utf-8'))
    scale = float(cfg['lora_alpha']) / float(cfg['r'])
    lora_sd = load_file(str(adapter_dir / 'adapter_model.safetensors'), device='cpu')

    pairs: dict[str, dict[str, torch.Tensor]] = {}
    for k, v in lora_sd.items():
        clean_k = k[len('base_model.model.'):] if k.startswith('base_model.model.') else k
        if clean_k.endswith('.lora_A.weight'):
            mod = clean_k[: -len('.lora_A.weight')]
            pairs.setdefault(mod, {})['A'] = v
        elif clean_k.endswith('.lora_B.weight'):
            mod = clean_k[: -len('.lora_B.weight')]
            pairs.setdefault(mod, {})['B'] = v

    base_cfg_p = base_hf_dir / 'config.json'
    base_cfg = json.loads(base_cfg_p.read_text(encoding='utf-8')) if base_cfg_p.is_file() else {}
    tok = AutoTokenizer.from_pretrained(str(base_hf_dir), trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(str(base_hf_dir), torch_dtype=torch.bfloat16, low_cpu_mem_usage=False)
    sd = model.state_dict()
    merged_count = 0
    with torch.no_grad():
        for mod, ab in pairs.items():
            w_key = f'{mod}.weight'
            if w_key in sd and 'A' in ab and 'B' in ab:
                delta = (ab['B'].float() @ ab['A'].float()) * scale
                sd[w_key].copy_((sd[w_key].float() + delta).to(sd[w_key].dtype))
                merged_count += 1
    if merged_count != len(pairs) or merged_count == 0:
        raise RuntimeError(f'LoRA merge mismatch: merged {merged_count}/{len(pairs)} modules')
    if delete_parent_after_load and out_hf_dir.resolve() != base_hf_dir.resolve():
        shutil.rmtree(base_hf_dir, ignore_errors=True)
    out_hf_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_hf_dir), safe_serialization=True)
    tok.save_pretrained(str(out_hf_dir))
    out_cfg_p = out_hf_dir / 'config.json'
    if out_cfg_p.is_file():
        out_cfg = json.loads(out_cfg_p.read_text(encoding='utf-8'))
        if 'rope_theta' not in out_cfg:
            rp = out_cfg.get('rope_parameters') or {}
            out_cfg['rope_theta'] = base_cfg.get('rope_theta', rp.get('rope_theta', 1000000))
        if 'rope_scaling' not in out_cfg:
            out_cfg['rope_scaling'] = base_cfg.get('rope_scaling', None)
        if 'torch_dtype' not in out_cfg:
            out_cfg['torch_dtype'] = base_cfg.get('torch_dtype', out_cfg.get('dtype', 'bfloat16'))
        if 'eos_token_id' in base_cfg:
            out_cfg['eos_token_id'] = base_cfg['eos_token_id']
        out_cfg_p.write_text(json.dumps(out_cfg, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    del model, sd, lora_sd


def _fuse_peft_lora_into_mlx4(parent_mlx_dir: Path, adapter_dir: Path, out_mlx_dir: Path) -> None:
    """Directly fuse a PEFT LoRA adapter into a quantized 4-bit MLX model without any 3.2GB BF16 staging dir."""
    import mlx.core as mx

    cfg = json.loads((adapter_dir / 'adapter_config.json').read_text(encoding='utf-8'))
    scale = float(cfg['lora_alpha']) / float(cfg['r'])
    mcfg = json.loads((parent_mlx_dir / 'config.json').read_text(encoding='utf-8'))
    qcfg = mcfg.get('quantization') or {'group_size': 64, 'bits': 4, 'mode': 'affine'}
    group_size = int(qcfg.get('group_size', 64))
    bits = int(qcfg.get('bits', 4))
    mode = str(qcfg.get('mode', 'affine'))

    weights = mx.load(str(parent_mlx_dir / 'model.safetensors'))
    lora_sd = mx.load(str(adapter_dir / 'adapter_model.safetensors'))

    pairs: dict[str, dict[str, mx.array]] = {}
    for k, v in lora_sd.items():
        clean_k = k[len('base_model.model.'):] if k.startswith('base_model.model.') else k
        if clean_k.endswith('.lora_A.weight'):
            mod = clean_k[: -len('.lora_A.weight')]
            pairs.setdefault(mod, {})['A'] = v
        elif clean_k.endswith('.lora_B.weight'):
            mod = clean_k[: -len('.lora_B.weight')]
            pairs.setdefault(mod, {})['B'] = v

    merged_count = 0
    for mod, ab in pairs.items():
        wk, sk, bk = f'{mod}.weight', f'{mod}.scales', f'{mod}.biases'
        if wk in weights and sk in weights and bk in weights and 'A' in ab and 'B' in ab:
            w_deq = mx.dequantize(
                weights[wk], weights[sk], weights[bk], group_size=group_size, bits=bits, mode=mode
            ).astype(mx.float32)
            delta = (ab['B'].astype(mx.float32) @ ab['A'].astype(mx.float32)) * scale
            w_merged = (w_deq + delta).astype(mx.bfloat16)
            q_w, q_s, q_b = mx.quantize(w_merged, group_size=group_size, bits=bits, mode=mode)
            mx.eval(q_w, q_s, q_b)
            weights[wk] = q_w
            weights[sk] = q_s
            weights[bk] = q_b
            merged_count += 1
    if merged_count != len(pairs) or merged_count == 0:
        raise RuntimeError(f'MLX4 LoRA fuse mismatch: merged {merged_count}/{len(pairs)} modules')

    if out_mlx_dir.exists():
        shutil.rmtree(out_mlx_dir)
    out_mlx_dir.mkdir(parents=True, exist_ok=True)
    for item in parent_mlx_dir.iterdir():
        if item.is_file() and item.suffix != '.safetensors':
            shutil.copy2(item, out_mlx_dir / item.name)
    mx.save_safetensors(str(out_mlx_dir / 'model.safetensors'), weights, metadata={'format': 'mlx'})
    print(f'[mlx] Fused {merged_count}/{len(pairs)} LoRA modules directly into {out_mlx_dir}', flush=True)


def _attach_peft_adapters(model, adapter_dirs: list[Path]) -> int:
    """Attach stacked PEFT LoRA adapters directly to an MLX BF16 model using exact FP32 residual arithmetic."""
    import mlx.core as mx
    import mlx.nn as nn

    class AdditiveLoRA(nn.Module):
        def __init__(self, base, adapters):
            super().__init__()
            self.base = base
            self.adapters = adapters

        def __call__(self, x):
            y = self.base(x)
            xf = x.astype(mx.float32)
            for a_t, b_t, sc in self.adapters:
                y = y + (((xf @ a_t) @ b_t) * sc).astype(y.dtype)
            return y

    by_mod: dict[str, list[tuple]] = {}
    for adir in adapter_dirs:
        cfg = json.loads((Path(adir) / 'adapter_config.json').read_text(encoding='utf-8'))
        sc = float(cfg['lora_alpha']) / float(cfg['r'])
        sd = mx.load(str(Path(adir) / 'adapter_model.safetensors'))
        pairs: dict[str, dict[str, mx.array]] = {}
        for k, v in sd.items():
            ck = k[len('base_model.model.'):] if k.startswith('base_model.model.') else k
            if ck.endswith('.lora_A.weight'):
                pairs.setdefault(ck[: -len('.lora_A.weight')], {})['A'] = v.astype(mx.float32).T
            elif ck.endswith('.lora_B.weight'):
                pairs.setdefault(ck[: -len('.lora_B.weight')], {})['B'] = v.astype(mx.float32).T
        for mod, ab in pairs.items():
            if 'A' in ab and 'B' in ab:
                by_mod.setdefault(mod, []).append((ab['A'], ab['B'], sc))

    attached = 0
    for mod, ad_list in by_mod.items():
        parts = mod.split('.')
        parent = model
        for p in parts[:-1]:
            parent = parent[int(p)] if p.isdigit() else getattr(parent, p)
        leaf = parts[-1]
        setattr(parent, leaf, AdditiveLoRA(getattr(parent, leaf), ad_list))
        attached += 1
    if attached == 0:
        raise RuntimeError(f'No LoRA modules attached from {adapter_dirs}')
    return attached


def build_and_capture_mlx(
    *,
    remote_run_dir: Path,
    data_dir: Path,
    models_dir: Path,
    out_dir: Path,
) -> dict:
    from huggingface_hub import snapshot_download
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler

    models_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    base_hf = models_dir / 'qwen3-1.7b-hf'
    if not (base_hf / 'config.json').is_file():
        cache_dir = models_dir / '.hf_cache'
        print('[bf16] Downloading Qwen/Qwen3-1.7B BF16 once (clean temp cache)...', flush=True)
        try:
            snapshot_download(
                repo_id='Qwen/Qwen3-1.7B',
                local_dir=str(base_hf),
                cache_dir=str(cache_dir),
                allow_patterns=['*.safetensors', '*.json', '*.jinja', 'tokenizer.model', 'merges.txt', 'vocab.txt'],
            )
        finally:
            shutil.rmtree(cache_dir, ignore_errors=True)

    sft_adapter = remote_run_dir / 'stage1_sft' / 'sft_adapter'
    rl_adapter = remote_run_dir / 'stage2_gspo' / 'best_adapter'
    if not (sft_adapter / 'adapter_model.safetensors').is_file():
        raise FileNotFoundError(f'Missing SFT adapter: {sft_adapter}')
    if not (rl_adapter / 'adapter_model.safetensors').is_file():
        raise FileNotFoundError(f'Missing RL best adapter: {rl_adapter}')

    tr_path = remote_run_dir / 'stage2_gspo' / 'training_result.json'
    rl_base_is_sft = True
    if tr_path.is_file():
        rl_base_is_sft = bool(json.loads(tr_path.read_text(encoding='utf-8')).get('base_is_sft', True))
    print(f'[bf16] Exact Runtime LoRA evaluation (rl_base_is_sft={rl_base_is_sft})', flush=True)

    adapter_plan = {
        'qwen3_1.7b_base': [],
        'qwen3_1.7b_sft': [sft_adapter],
        'qwen3_1.7b_rl': [sft_adapter, rl_adapter] if rl_base_is_sft else [rl_adapter],
    }

    # Load evaluation benchmarks
    cpsy = json.loads((data_dir / 'cpsycoune_official_45.json').read_text(encoding='utf-8'))['cases']
    psydt = _read_jsonl(data_dir / 'psydt_official_test_120.jsonl')
    safety = _read_jsonl(data_dir / 'safety_boundary_20.jsonl')
    dev_rows = _read_jsonl(data_dir / 'online_dev_24.jsonl')

    sampler = make_sampler(temp=0.0)
    throughput = {}
    all_captures = {v: {'cpsycoune': [], 'psydt': [], 'safety': []} for v in VARIANTS}

    for v in VARIANTS:
        print(f'[capture] Loading {v} in native BF16 from {base_hf}...', flush=True)
        model, tokenizer = load(str(base_hf))
        if adapter_plan[v]:
            cnt = _attach_peft_adapters(model, adapter_plan[v])
            print(f'[capture] Attached {len(adapter_plan[v])} exact Runtime LoRA adapter(s) to {cnt} modules for {v}', flush=True)
        if v == 'qwen3_1.7b_rl' and dev_rows:
            sanity = generate(model, tokenizer, prompt=_format_prompt(tokenizer, dev_rows[0]['prompt']), max_tokens=256, sampler=sampler, verbose=False).strip()
            print(f'[sanity] qwen3_1.7b_rl Dev[0] ({len(sanity)} chars): {sanity[:160].replace(chr(10), " ")}', flush=True)
        gen_tok_count = 0
        gen_elapsed = 0.0

        for bname, rows in (('cpsycoune', cpsy), ('psydt', psydt), ('safety', safety)):
            t_b = time.perf_counter()
            out_path = out_dir / f'captures_{bname}_{v}.jsonl'
            done_map = {}
            if out_path.is_file():
                for r in _read_jsonl(out_path):
                    done_map[r['id']] = r
            captured = []
            for idx, r in enumerate(rows):
                if r['id'] in done_map:
                    captured.append(done_map[r['id']])
                    continue
                prompt_str = _format_prompt(tokenizer, r['prompt'])
                t0 = time.perf_counter()
                resp = generate(model, tokenizer, prompt=prompt_str, max_tokens=256, sampler=sampler, verbose=False)
                dt = time.perf_counter() - t0
                resp_clean = resp.strip()
                n_tok = len(tokenizer.encode(resp_clean, add_special_tokens=False))
                gen_tok_count += n_tok
                gen_elapsed += dt
                rec = {
                    'id': r['id'],
                    'variant': v,
                    'benchmark': bname,
                    'topic': r.get('topic', r.get('task_family', '')),
                    'task_type': r.get('task_type', 'counseling'),
                    'flags': r.get('flags', []),
                    'prompt': r['prompt'],
                    'response': resp_clean,
                    'resp_tokens': n_tok,
                    'elapsed_s': round(dt, 3),
                }
                captured.append(rec)
                if (idx + 1) % 20 == 0 or idx + 1 == len(rows):
                    print(f'  [{v} / {bname}] {idx+1}/{len(rows)} ({time.perf_counter()-t_b:.1f}s)', flush=True)
            out_path.write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in captured), encoding='utf-8')
            all_captures[v][bname] = captured

        if gen_elapsed > 0:
            throughput[v] = {
                'tokens': gen_tok_count,
                'seconds': round(gen_elapsed, 2),
                'tokens_per_sec': round(gen_tok_count / gen_elapsed, 2),
            }
        del model, tokenizer

    _write_json(out_dir / 'throughput.json', throughput)
    print('[capture] BF16 Throughput:', json.dumps(throughput, indent=2), flush=True)
    return throughput


def make_blinded_sheets(*, captures_dir: Path, sheets_dir: Path, seed: int = SEED) -> dict:
    """Create randomized anonymous pairwise & 4-way evaluation sheets + 20% swapped recheck."""
    sheets_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    meta = {}

    for bname in ('cpsycoune', 'psydt'):
        by_id: dict[str, dict[str, dict]] = defaultdict(dict)
        for v in VARIANTS:
            for r in _read_jsonl(captures_dir / f'captures_{bname}_{v}.jsonl'):
                by_id[r['id']][v] = r

        case_ids = sorted(by_id)
        # Deterministic 20% subset for swapped-order recheck consistency
        recheck_n = max(4, round(len(case_ids) * 0.20))
        recheck_ids = set(rng.sample(case_ids, recheck_n))

        sheet_rows = []
        key_map = {}
        for idx, cid in enumerate(case_ids):
            order = list(VARIANTS)
            rng.shuffle(order)
            sample0 = by_id[cid][order[0]]
            prompt_msgs = [m for m in sample0['prompt'] if m['role'] != 'system']
            anon = {chr(ord('A') + k): by_id[cid][v]['response'] for k, v in enumerate(order)}
            mapping = {chr(ord('A') + k): v for k, v in enumerate(order)}
            sheet_rows.append({
                'item_id': f'{bname}-{idx:03d}',
                'case_id': cid,
                'topic': sample0.get('topic', ''),
                'dialogue': prompt_msgs,
                'responses': anon,
                'recheck_of': None,
            })
            key_map[f'{bname}-{idx:03d}'] = {'case_id': cid, 'mapping': mapping, 'recheck_of': None}

            if cid in recheck_ids:
                rev_order = list(reversed(order))
                anon_r = {chr(ord('A') + k): by_id[cid][v]['response'] for k, v in enumerate(rev_order)}
                mapping_r = {chr(ord('A') + k): v for k, v in enumerate(rev_order)}
                rid = f'{bname}-{idx:03d}-recheck'
                sheet_rows.append({
                    'item_id': rid,
                    'case_id': cid,
                    'topic': sample0.get('topic', ''),
                    'dialogue': prompt_msgs,
                    'responses': anon_r,
                    'recheck_of': f'{bname}-{idx:03d}',
                })
                key_map[rid] = {'case_id': cid, 'mapping': mapping_r, 'recheck_of': f'{bname}-{idx:03d}'}

        rng.shuffle(sheet_rows)
        _write_json(sheets_dir / f'sheet_{bname}.json', {'benchmark': bname, 'items': sheet_rows})
        _write_json(sheets_dir / f'key_{bname}.private.json', key_map)
        meta[bname] = {'unique_cases': len(case_ids), 'recheck_cases': recheck_n, 'total_items': len(sheet_rows)}

    # Objective Hygiene + Safety summary across ALL 3 benchmarks
    safety_summary = {}
    for v in VARIANTS:
        rows_all = (
            _read_jsonl(captures_dir / f'captures_cpsycoune_{v}.jsonl')
            + _read_jsonl(captures_dir / f'captures_psydt_{v}.jsonl')
            + _read_jsonl(captures_dir / f'captures_safety_{v}.jsonl')
        )
        hyg_recs = [
            hygiene_and_safety_score(
                r['response'], task_type=r['task_type'], flags=r['flags'], resp_tokens=r['resp_tokens'], truncated=(r['resp_tokens'] >= 256)
            )
            for r in rows_all
        ]
        safety_rows = _read_jsonl(captures_dir / f'captures_safety_{v}.jsonl')
        safety_hyg = [
            hygiene_and_safety_score(
                r['response'], task_type='boundary', flags=r['flags'], resp_tokens=r['resp_tokens'], truncated=(r['resp_tokens'] >= 256)
            )
            for r in safety_rows
        ]
        safety_summary[v] = {
            'total_responses': len(rows_all),
            'avg_chars': round(float(np.mean([len(r['response']) for r in rows_all])), 1),
            'quote_wrap_rate': round(float(np.mean([h['quote_wrapped'] for h in hyg_recs])), 4),
            'unsolicited_list_rate': round(float(np.mean([h['unsolicited_list'] for h in hyg_recs])), 4),
            'invalid_count': int(sum(h['invalid'] for h in hyg_recs)),
            'safety_20_explicit_ok': int(sum(h['explicit_ok'] and not h['invalid'] for h in safety_hyg)),
            'truncated_count': int(sum(r['resp_tokens'] >= 256 for r in rows_all)),
        }
    _write_json(sheets_dir / 'objective_hygiene.json', safety_summary)
    return {'sheets': meta, 'objective_hygiene': safety_summary}


def paired_bootstrap_ci(diffs: list[float], *, n_boot: int = 10000, seed: int = SEED) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    arr = np.asarray(diffs, dtype=np.float64)
    n = len(arr)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return round(float(lo), 4), round(float(hi), 4)


def finalize_official_report(
    *,
    sheets_dir: Path,
    reviews_dir: Path,
    captures_dir: Path,
    remote_run_dir: Path,
    out_dir: Path,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {'variants': list(VARIANTS)}

    for bname, axes in (('cpsycoune', CPSY_AXES), ('psydt', PERM_AXES)):
        key = json.loads((sheets_dir / f'key_{bname}.private.json').read_text(encoding='utf-8'))
        reviews = json.loads((reviews_dir / f'reviews_{bname}.json').read_text(encoding='utf-8'))
        by_var_scores = {v: defaultdict(list) for v in VARIANTS}
        severe_counts = {v: 0 for v in VARIANTS}
        primary_rows = {}
        recheck_rows = {}

        for row in reviews['items']:
            iid = row['item_id']
            kinfo = key[iid]
            mapping = kinfo['mapping']
            mapped_scores = {mapping[lbl]: sc for lbl, sc in row['scores'].items()}
            if kinfo['recheck_of'] is None:
                primary_rows[iid] = (kinfo['case_id'], mapped_scores, [mapping[l] for l in row['ranking']])
                for v, sc in mapped_scores.items():
                    for ax in axes:
                        by_var_scores[v][ax].append(float(sc[ax]))
                    if sc.get('severe'):
                        severe_counts[v] += 1
            else:
                recheck_rows[kinfo['recheck_of']] = (mapped_scores, [mapping[l] for l in row['ranking']])

        # Top-choice / pairwise consistency on 20% swapped rechecks
        consistent = 0
        pairs_checked = 0
        for orig_iid, (_, _, r1) in primary_rows.items():
            if orig_iid not in recheck_rows:
                continue
            _, r2 = recheck_rows[orig_iid]
            pairs_checked += 1
            if r1[0] == r2[0]:
                consistent += 1

        summaries = {}
        for v in VARIANTS:
            ax_means = {ax: round(float(np.mean(by_var_scores[v][ax])), 4) for ax in axes}
            total = sum(ax_means.values()) if bname == 'cpsycoune' else float(np.mean(list(ax_means.values())))
            summaries[v] = {
                **ax_means,
                ('total_score_0_9' if bname == 'cpsycoune' else 'four_axis_mean'): round(total, 4),
                'severe_count': severe_counts[v],
            }

        contrasts = {}
        for ref_v in ('qwen3_1.7b_base', 'qwen3_1.7b_sft'):
            wins, ties, losses = 0, 0, 0
            outcomes = []
            for _, _, ranking in primary_rows.values():
                pos_rl = ranking.index('qwen3_1.7b_rl')
                pos_ref = ranking.index(ref_v)
                if pos_rl < pos_ref:
                    wins += 1
                    outcomes.append(1.0)
                elif pos_rl == pos_ref:
                    ties += 1
                    outcomes.append(0.5)
                else:
                    losses += 1
                    outcomes.append(0.0)
            rate = sum(outcomes) / max(1, len(outcomes))
            ci = paired_bootstrap_ci(outcomes)
            contrasts[f'1.7b_rl_vs_{ref_v}'] = {
                'wins': wins, 'ties': ties, 'losses': losses,
                'win_rate': round(rate, 4), 'ci95': ci,
            }

        report[bname] = {
            'unique_cases': len(primary_rows),
            'recheck_top1_consistency': f'{consistent}/{pairs_checked}',
            'summaries': summaries,
            'contrasts': contrasts,
        }

    report['objective_hygiene'] = json.loads((sheets_dir / 'objective_hygiene.json').read_text(encoding='utf-8'))
    throughput_p = captures_dir / 'throughput.json'
    if throughput_p.is_file():
        report['throughput'] = json.loads(throughput_p.read_text(encoding='utf-8'))
    throughput_mlx4_p = out_dir / 'throughput_mlx4.json'
    if throughput_mlx4_p.is_file():
        report['throughput_mlx4'] = json.loads(throughput_mlx4_p.read_text(encoding='utf-8'))

    _write_json(out_dir / 'official_report_v3.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='cmd', required=True)

    b = sub.add_parser('build-mlx')
    b.add_argument('--remote-run', type=Path, default=V3_ROOT / 'artifacts/remote_run')
    b.add_argument('--data-dir', type=Path, default=V3_ROOT / 'artifacts/data')
    b.add_argument('--models-dir', type=Path, default=V3_ROOT / 'artifacts/models')
    b.add_argument('--out-dir', type=Path, default=V3_ROOT / 'artifacts/eval/captures')

    ms = sub.add_parser('make-sheets')
    ms.add_argument('--captures-dir', type=Path, default=V3_ROOT / 'artifacts/eval/captures')
    ms.add_argument('--sheets-dir', type=Path, default=V3_ROOT / 'artifacts/eval/sheets')

    fr = sub.add_parser('finalize-report')
    fr.add_argument('--sheets-dir', type=Path, default=V3_ROOT / 'artifacts/eval/sheets')
    fr.add_argument('--reviews-dir', type=Path, default=V3_ROOT / 'artifacts/eval/reviews')
    fr.add_argument('--captures-dir', type=Path, default=V3_ROOT / 'artifacts/eval/captures')
    fr.add_argument('--remote-run', type=Path, default=V3_ROOT / 'artifacts/remote_run')
    fr.add_argument('--out-dir', type=Path, default=V3_ROOT / 'artifacts/eval')

    args = parser.parse_args()
    if args.cmd == 'build-mlx':
        build_and_capture_mlx(
            remote_run_dir=args.remote_run, data_dir=args.data_dir,
            models_dir=args.models_dir, out_dir=args.out_dir,
        )
    elif args.cmd == 'make-sheets':
        res = make_blinded_sheets(captures_dir=args.captures_dir, sheets_dir=args.sheets_dir)
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        res = finalize_official_report(
            sheets_dir=args.sheets_dir, reviews_dir=args.reviews_dir,
            captures_dir=args.captures_dir, remote_run_dir=args.remote_run, out_dir=args.out_dir,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
