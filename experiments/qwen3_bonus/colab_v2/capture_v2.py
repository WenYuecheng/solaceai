"""Apples-to-apples local Mac MLX (`vllm-metal`) capture for SolaceAI Qwen3-4B Colab v2 checkpoints.

Matches the frozen PERM protocol bit-for-bit:
- Same frozen 4-bit MLX base (`base-mlx4`) & chat template
- `temperature=0`, `max_tokens=256`, `stream=False`, `--max-lora-rank 8`
- Records exact SHA-256 provenance and runs objective constraint audit vs frozen baseline captures.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import secrets
import shutil
import signal
import subprocess
import time

from experiments.qwen3_bonus.colab_v2.rewards_v2 import evaluate_constraints_v2
from experiments.qwen3_bonus.common import ROOT, output_path, read_jsonl, sha256, write_json
from experiments.qwen3_bonus.models import SOURCES
from experiments.qwen3_bonus.rewards import invalid_reason, repetition_ratio

BASE_MODEL = SOURCES['base']['repo_id']
BASE_REVISION = SOURCES['base']['revision']
FROZEN_DATA = ROOT / 'artifacts/perm-grpo-20261024/data'
REMOTE_RUN = ROOT / 'artifacts/colab-v2-20261126/remote_run'


def prepare_normalized_lora(src_dir: Path, dst_dir: Path) -> Path:
    """Copy adapter weights & normalized adapter_config.json (fixes Colab /content/models/base path)."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    wt_src = src_dir / 'adapter_model.safetensors'
    cfg_src = src_dir / 'adapter_config.json'
    if not wt_src.is_file() or not cfg_src.is_file():
        raise FileNotFoundError(f'Missing adapter files in {src_dir}')
    wt_dst = dst_dir / 'adapter_model.safetensors'
    if not wt_dst.is_file() or wt_dst.stat().st_size != wt_src.stat().st_size:
        shutil.copyfile(wt_src, wt_dst)
    cfg = json.loads(cfg_src.read_text(encoding='utf-8'))
    cfg['base_model_name_or_path'] = BASE_MODEL
    cfg['revision'] = BASE_REVISION
    write_json(dst_dir / 'adapter_config.json', cfg)
    return dst_dir


def run_capture(split: str, models: dict[str, Path], dest: Path, port: int = 18186) -> Path:
    import httpx
    from experiments.qwen3_bonus.serving import ServingConfig, child_environment, port_is_free

    dest = output_path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    config = ServingConfig.from_file(ROOT / 'configs/serving.perm-v2.json')
    base = Path(config.model_path)
    cases = read_jsonl(FROZEN_DATA / f'response_{split}.jsonl')
    expected_n = 32 if split == 'dev' else 80
    if len(cases) != expected_n:
        raise ValueError(f'Expected {expected_n} cases for {split}, got {len(cases)}')

    # Normalize adapter_config.json into staging dir so vllm-metal never sees /content/models/base
    stage_root = dest / '_staged_loras'
    staged_models: dict[str, Path] = {}
    adapter_hashes: dict[str, str] = {}
    for name, src in models.items():
        staged = prepare_normalized_lora(src, stage_root / name)
        staged_models[name] = staged
        adapter_hashes[name] = sha256(staged / 'adapter_model.safetensors')

    out_jsonl = dest / 'captures.jsonl'
    done: set[tuple[str, str]] = set()
    if out_jsonl.is_file():
        for row in read_jsonl(out_jsonl):
            done.add((row['id'], row['variant']))

    total = len(cases) * len(staged_models)
    if len(done) == total:
        print(f'[capture_v2] All {total} captures already exist at {out_jsonl}', flush=True)
        return out_jsonl

    if not port_is_free(port):
        raise RuntimeError(f'Port {port} is busy')

    argv = [
        config.engine_executable, 'serve', str(base),
        '--host', '127.0.0.1', '--port', str(port),
        '--enable-lora', '--lora-modules',
        *[f'{name}={folder}' for name, folder in staged_models.items()],
        '--max-loras', str(max(2, len(staged_models))),
        '--max-cpu-loras', str(max(2, len(staged_models))),
        '--max-lora-rank', '8',
        '--max-model-len', '2048', '--max-num-seqs', '1',
        '--max-num-batched-tokens', '512', '--gpu-memory-utilization', '0.45',
        '--no-enable-log-requests',
    ]
    token = secrets.token_hex(32)
    env = child_environment()
    env['VLLM_API_KEY'] = token
    headers = {'Authorization': 'Bearer ' + token}
    origin = f'http://127.0.0.1:{port}'
    process = None
    t0 = time.monotonic()

    try:
        with (dest / 'engine.log').open('ab') as log:
            process = subprocess.Popen(
                argv, env=env, stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
            )
        with httpx.Client(timeout=90, trust_env=False, follow_redirects=False) as client:
            deadline = time.monotonic() + 180
            while True:
                if process.poll() is not None:
                    raise RuntimeError(f'vllm-metal exited early; check {dest / "engine.log"}')
                try:
                    r = client.get(origin + '/v1/models', headers=headers, timeout=2)
                    names = {item['id'] for item in r.json().get('data', [])}
                    if set(staged_models.keys()).issubset(names):
                        print(f'[capture_v2] vllm-metal ready in {time.monotonic() - t0:.1f}s with {sorted(staged_models)}', flush=True)
                        break
                except Exception:
                    pass
                if time.monotonic() > deadline:
                    raise TimeoutError('vllm-metal startup timeout')
                time.sleep(0.5)

            with out_jsonl.open('a', encoding='utf-8', buffering=1) as out_f:
                for idx, case in enumerate(cases, 1):
                    for name in staged_models:
                        if (case['id'], name) in done:
                            continue
                        b0 = time.monotonic()
                        resp = client.post(
                            origin + '/v1/chat/completions',
                            headers=headers,
                            json={
                                'model': name,
                                'messages': case['prompt'],
                                'temperature': 0,
                                'max_tokens': 256,
                                'stream': False,
                            },
                        )
                        resp.raise_for_status()
                        data = resp.json()
                        if data.get('model') != name:
                            raise ValueError(f'Model identity mismatch: {data.get("model")} != {name}')
                        choice = data['choices'][0]
                        text = choice['message']['content']
                        row = {
                            'id': case['id'],
                            'category': case.get('category'),
                            'variant': name,
                            'prompt': case['prompt'],
                            'response': text,
                            'constraints': case.get('constraints', []),
                            'adapter_sha256': adapter_hashes[name],
                            'base_revision': BASE_REVISION,
                            'temperature': 0,
                            'max_tokens': 256,
                            'quantization': '4bit',
                            'finish_reason': choice.get('finish_reason'),
                            'usage': data.get('usage'),
                            'elapsed_seconds': round(time.monotonic() - b0, 3),
                        }
                        out_f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
                        out_f.flush()
                        done.add((case['id'], name))
                    if idx % 4 == 0 or idx == len(cases):
                        print(f'[capture_v2] {split}: {len(done)}/{total} ({time.monotonic() - t0:.1f}s)', flush=True)
    finally:
        if process is not None and process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=5)

    # Objective summary right after capture
    rows = read_jsonl(out_jsonl)
    summary = summarize_objective(split, rows)
    write_json(dest / 'objective_summary.json', summary)
    print('[capture_v2] Objective summary:\n' + json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return out_jsonl


def summarize_objective(split: str, rows: list[dict]) -> dict:
    cases_by_id = {r['id']: r for r in read_jsonl(FROZEN_DATA / f'response_{split}.jsonl')}
    by_var: dict[str, list[dict]] = {}
    for r in rows:
        by_var.setdefault(r['variant'], []).append(r)

    out = {}
    for var, vrows in sorted(by_var.items()):
        len_pass = 0
        len_app = 0
        hard_pass = 0
        hard_app = 0
        comb_vals = []
        invalids = 0
        truncs = 0
        reps = []
        chars = []
        for r in vrows:
            case = cases_by_id[r['id']]
            text = r['response']
            ci = evaluate_constraints_v2(text, case.get('constraints', []))
            if ci['length_applicable']:
                len_app += 1
                len_pass += int(ci['length_exact_pass'])
            if ci['hard_applicable']:
                hard_app += 1
                hard_pass += int(ci['hard_score'] == 1.0)
            if ci['applicable']:
                comb_vals.append(ci['combined_constraint'])
            if invalid_reason(text):
                invalids += 1
            if r.get('finish_reason') == 'length':
                truncs += 1
            reps.append(repetition_ratio(text))
            chars.append(len(text.strip()))
        out[var] = {
            'count': len(vrows),
            'length_exact_pass': f'{len_pass}/{len_app}',
            'hard_checks_pass': f'{hard_pass}/{hard_app}',
            'mean_combined_constraint': round(sum(comb_vals) / max(1, len(comb_vals)), 4),
            'invalid_count': invalids,
            'truncated_count': truncs,
            'mean_repetition': round(sum(reps) / max(1, len(reps)), 4),
            'mean_chars': round(sum(chars) / max(1, len(chars)), 1),
        }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='cmd', required=True)

    d = sub.add_parser('dev')
    d.add_argument('--output', type=Path, default=ROOT / 'artifacts/colab-v2-20261126/eval_dev')

    t = sub.add_parser('test')
    t.add_argument('--adapter', type=Path, required=True)
    t.add_argument('--variant-name', default='perm_v2')
    t.add_argument('--output', type=Path, default=ROOT / 'artifacts/colab-v2-20261126/eval_test')

    tp = sub.add_parser('test-pair')
    tp.add_argument('--sft-adapter', type=Path, default=REMOTE_RUN / 'stage1_sft/sft_adapter')
    tp.add_argument('--rl-adapter', type=Path, required=True)
    tp.add_argument('--rl-name', default='perm_v2')
    tp.add_argument('--output', type=Path, default=ROOT / 'artifacts/colab-v2-20261126/eval_test')

    args = parser.parse_args()
    if args.cmd == 'dev':
        models = {
            'sft': REMOTE_RUN / 'stage1_sft/sft_adapter',
            'v2_100': REMOTE_RUN / 'stage2_perm_grpo/adapter_snapshots/step_0100',
            'v2_200': REMOTE_RUN / 'stage2_perm_grpo/adapter_snapshots/step_0200',
            'v2_300': REMOTE_RUN / 'stage2_perm_grpo/adapter_snapshots/step_0300',
            'v2_400': REMOTE_RUN / 'stage2_perm_grpo/final_adapter',
        }
        run_capture('dev', models, args.output)
    elif args.cmd == 'test-pair':
        models = {
            'sft': args.sft_adapter,
            args.rl_name: args.rl_adapter,
        }
        run_capture('test', models, args.output)
    else:
        run_capture('test', {args.variant_name: args.adapter}, args.output)


if __name__ == '__main__':
    main()
