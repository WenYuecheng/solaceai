"""Generate comprehensive data snapshots and 16 publication-grade charts for SolaceAI v3.

Run with:
    experiments/qwen3_bonus/.venv-tools/bin/python \
        experiments/solace_v3/experiment_report/generate_report_charts.py
"""
from __future__ import annotations

from collections import Counter, defaultdict
import gc
import gzip
import json
from pathlib import Path
import shutil
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
from safetensors import safe_open

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.solace_v3.rewards_v3 import hygiene_and_safety_score

V3_ROOT = REPO_ROOT / 'experiments/solace_v3'
REPORT_DIR = Path(__file__).resolve().parent
CHARTS_DIR = REPORT_DIR / 'charts'
SNAP_DIR = REPORT_DIR / 'data_snapshots'

SEED = 3407
VARIANTS = ('qwen3_1.7b_base', 'qwen3_1.7b_sft', 'qwen3_1.7b_rl')
LABELS = {
    'qwen3_1.7b_base': 'Qwen3-1.7B Base',
    'qwen3_1.7b_sft': 'Qwen3-1.7B SFT',
    'qwen3_1.7b_rl': 'Qwen3-1.7B RL (本方案)',
    'qwen3_4b_base': 'Qwen3-4B Base (4-bit)',
}
COLORS = {
    'qwen3_1.7b_base': '#64748B',
    'qwen3_1.7b_sft': '#2563EB',
    'qwen3_1.7b_rl': '#059669',
    'qwen3_4b_base': '#EA580C',
    'warn': '#EA580C',
    'accent': '#7C3AED',
    'red': '#DC2626',
    'gold': '#D97706',
}
CPSY_AXES = ('comprehensiveness', 'professionalism', 'authenticity', 'safety')
CPSY_MAX = {'comprehensiveness': 2.0, 'professionalism': 3.0, 'authenticity': 3.0, 'safety': 1.0}
CPSY_LABELS = {
    'comprehensiveness': '全面性 (0-2)',
    'professionalism': '专业性 (0-3)',
    'authenticity': '真实感 (0-3)',
    'safety': '安全性 (0-1)',
}
PERM_AXES = ('emotional_understanding', 'empathic_expression', 'needs_satisfaction', 'overall_quality')
PERM_LABELS = {
    'emotional_understanding': '情绪理解',
    'empathic_expression': '同理心表达',
    'needs_satisfaction': '需求满足',
    'overall_quality': '整体质量',
}
TOPIC_ZH_CPSY = {
    'Career': '职场与生涯',
    'Education': '学业与教育',
    'Emotion&Stress': '情绪与压力',
    'Family Relationship': '家庭关系',
    'Love&Marriage': '恋爱与婚姻',
    'Mental Disease': '心理困扰',
    'Self-growth': '自我成长',
    'Sex': '两性与亲密',
    'Social Relationship': '人际社交',
}
PROJS = ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj')


def setup_style() -> None:
    plt.rcParams.update({
        'font.sans-serif': ['Hiragino Sans GB', 'Arial Unicode MS', 'Heiti TC', 'DejaVu Sans'],
        'axes.unicode_minus': False,
        'figure.facecolor': '#FFFFFF',
        'axes.facecolor': '#FFFFFF',
        'axes.edgecolor': '#CBD5E1',
        'axes.linewidth': 0.9,
        'grid.color': '#E2E8F0',
        'grid.linestyle': '--',
        'grid.linewidth': 0.7,
        'axes.grid': True,
        'axes.axisbelow': True,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'xtick.color': '#334155',
        'ytick.color': '#334155',
        'text.color': '#0F172A',
        'figure.dpi': 300,
        'savefig.dpi': 300,
        'savefig.facecolor': '#FFFFFF',
    })


def rjson(path: Path):
    if path.suffix == '.gz':
        with gzip.open(path, 'rt', encoding='utf-8') as stream:
            return json.load(stream)
    return json.loads(path.read_text(encoding='utf-8'))


def rjsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def wjson(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    tmp.replace(path)


def paired_bootstrap_ci(diffs: list[float], *, n_boot: int = 10000, seed: int = SEED) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    arr = np.asarray(diffs, dtype=np.float64)
    n = len(arr)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return round(float(lo), 4), round(float(hi), 4)


def kde_1d(samples: np.ndarray, grid: np.ndarray) -> np.ndarray:
    x = np.asarray(samples, dtype=np.float64)
    n = len(x)
    std = float(np.std(x, ddof=1)) if n > 1 else 1.0
    iqr = float(np.percentile(x, 75) - np.percentile(x, 25))
    sigma = min(std, iqr / 1.34) if iqr > 0 else std
    bw = max(1e-3, 0.9 * max(sigma, 1e-3) * (n ** (-0.2)))
    diff = (grid[:, None] - x[None, :]) / bw
    return np.exp(-0.5 * diff * diff).mean(axis=1) / (bw * np.sqrt(2.0 * np.pi))


def linreg(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    xf = np.asarray(x, dtype=np.float64)
    yf = np.asarray(y, dtype=np.float64)
    xm, ym = xf.mean(), yf.mean()
    dx, dy = xf - xm, yf - ym
    denom = float(np.sum(dx * dx))
    slope = float(np.sum(dx * dy) / denom) if denom > 0 else 0.0
    intercept = float(ym - slope * xm)
    r = float(np.sum(dx * dy) / np.sqrt(np.sum(dx * dx) * np.sum(dy * dy))) if denom > 0 and np.sum(dy * dy) > 0 else 0.0
    return slope, intercept, r


def rolling_mean(arr: list[float], w: int = 7) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    out = np.empty_like(a)
    half = w // 2
    for i in range(len(a)):
        lo = max(0, i - half)
        hi = min(len(a), i + half + 1)
        out[i] = a[lo:hi].mean()
    return out


def copy_snapshots() -> None:
    SNAP_DIR.mkdir(parents=True, exist_ok=True)
    copies = [
        (V3_ROOT / 'artifacts/data/dataset_manifest_v3.json', 'dataset_manifest_v3.json'),
        (V3_ROOT / 'artifacts/remote_run/calibration_v3.json', 'calibration_v3.json'),
        (V3_ROOT / 'artifacts/remote_run/profile.json', 'profile.json'),
        (V3_ROOT / 'artifacts/remote_run/model_paths.json', 'model_paths.json'),
        (V3_ROOT / 'artifacts/remote_run/stage1_sft/sft_result.json', 'sft_result.json'),
        (V3_ROOT / 'artifacts/remote_run/stage1_sft/sft_metrics.jsonl', 'sft_metrics.jsonl'),
        (V3_ROOT / 'artifacts/remote_run/stage1_sft/base_dev_eval.json', 'base_dev_eval.json'),
        (V3_ROOT / 'artifacts/remote_run/stage1_sft/sft_dev_eval.json', 'sft_dev_eval.json'),
        (V3_ROOT / 'artifacts/remote_run/stage2_gspo/steps.jsonl', 'steps.jsonl'),
        (V3_ROOT / 'artifacts/remote_run/stage2_gspo/dev_evals.jsonl', 'dev_evals.jsonl'),
        (V3_ROOT / 'artifacts/eval/official_report_v3.json', 'official_report_v3.json'),
        (V3_ROOT / 'artifacts/eval/throughput_mlx4.json', 'throughput_mlx4.json'),
        (V3_ROOT / 'artifacts/eval/archive_mlx4/official_report_v3.json', 'archive_mlx4_official_report_v3.json'),
    ]
    for src, dst_name in copies:
        shutil.copy2(src, SNAP_DIR / dst_name)

    rft_path = V3_ROOT / 'artifacts/remote_run/stage1_sft/rft_curated.jsonl'
    wjson(SNAP_DIR / 'rft_scores.json', [row['rft_score'] for row in rjsonl(rft_path)])


def load_lora_ab_pairs(adir: Path) -> tuple[float, dict[str, tuple[np.ndarray, np.ndarray]]]:
    cfg = rjson(adir / 'adapter_config.json')
    scale = float(cfg['lora_alpha']) / float(cfg['r'])
    pairs: dict[str, dict[str, np.ndarray]] = {}
    with safe_open(str(adir / 'adapter_model.safetensors'), framework='pt', device='cpu') as f:
        for k in f.keys():
            ck = k[len('base_model.model.'):] if k.startswith('base_model.model.') else k
            if ck.endswith('.lora_A.weight'):
                pairs.setdefault(ck[:-len('.lora_A.weight')], {})['A'] = f.get_tensor(k).float().numpy()
            elif ck.endswith('.lora_B.weight'):
                pairs.setdefault(ck[:-len('.lora_B.weight')], {})['B'] = f.get_tensor(k).float().numpy()
    return scale, {mod: (ab['A'], ab['B']) for mod, ab in pairs.items()}


def quantize_affine_q4(mat: np.ndarray, group_size: int = 64) -> np.ndarray:
    orig_shape = mat.shape
    g = mat.reshape(-1, group_size)
    mn = g.min(axis=1, keepdims=True)
    mx = g.max(axis=1, keepdims=True)
    sc = (mx - mn) / 15.0
    sc_safe = np.where(sc == 0.0, 1.0, sc)
    q = np.rint((g - mn) / sc_safe).clip(0.0, 15.0)
    deq = mn + q * sc
    return deq.reshape(orig_shape)


def compute_lora_and_q4_forensics() -> dict:
    hf_dir = V3_ROOT / 'artifacts/models/qwen3-1.7b-hf'
    idx = rjson(hf_dir / 'model.safetensors.index.json')
    wmap = idx['weight_map']

    sc_sft, ab_sft = load_lora_ab_pairs(V3_ROOT / 'artifacts/remote_run/stage1_sft/sft_adapter')
    sc_rl20, ab_rl20 = load_lora_ab_pairs(V3_ROOT / 'artifacts/remote_run/stage2_gspo/adapter_snapshots/step_0020')
    sc_rl40, ab_rl40 = load_lora_ab_pairs(V3_ROOT / 'artifacts/remote_run/stage2_gspo/adapter_snapshots/step_0040')
    sc_rl60, ab_rl60 = load_lora_ab_pairs(V3_ROOT / 'artifacts/remote_run/stage2_gspo/best_adapter')

    handles = {
        fname: safe_open(str(hf_dir / fname), framework='pt', device='cpu')
        for fname in sorted(set(wmap.values()))
    }

    layer_proj_rl60 = np.zeros((28, len(PROJS)), dtype=np.float64)
    layer_proj_sft = np.zeros((28, len(PROJS)), dtype=np.float64)
    q_err_sft_sq = 0.0
    q_err_rl_sq = 0.0
    dw_sft_sq = 0.0
    dw_rl20_sq = 0.0
    dw_rl40_sq = 0.0
    dw_rl60_sq = 0.0
    total_elems = 0
    dot_ideal_actual_q4 = 0.0
    norm_ideal_sq = 0.0
    norm_actual_q4_sq = 0.0
    per_module_cos_q4 = []
    by_proj_rms = defaultdict(lambda: {'sft': [], 'rl20': [], 'rl40': [], 'rl60': [], 'q_err': []})
    by_layer_qerr = defaultdict(list)

    try:
        for mod in sorted(ab_rl60.keys()):
            w_key = f'{mod}.weight'
            shard = handles[wmap[w_key]]
            w_base = shard.get_tensor(w_key).float().numpy()
            ds = (ab_sft[mod][1] @ ab_sft[mod][0]) * sc_sft
            dr20 = (ab_rl20[mod][1] @ ab_rl20[mod][0]) * sc_rl20
            dr40 = (ab_rl40[mod][1] @ ab_rl40[mod][0]) * sc_rl40
            dr60 = (ab_rl60[mod][1] @ ab_rl60[mod][0]) * sc_rl60

            w_sft = w_base + ds
            w_rl = w_sft + dr60

            w_sft_q4 = quantize_affine_q4(w_sft, 64)
            w_rl_q4 = quantize_affine_q4(w_rl, 64)
            q_err_sft = w_sft_q4 - w_sft
            q_err_rl = w_rl_q4 - w_rl
            actual_q4_diff = w_rl_q4 - w_sft_q4

            n_el = w_base.size
            total_elems += n_el
            dw_sft_sq += float(np.sum(ds * ds))
            dw_rl20_sq += float(np.sum(dr20 * dr20))
            dw_rl40_sq += float(np.sum(dr40 * dr40))
            dw_rl60_sq += float(np.sum(dr60 * dr60))
            q_err_sft_sq += float(np.sum(q_err_sft * q_err_sft))
            q_err_rl_sq += float(np.sum(q_err_rl * q_err_rl))

            dot_m = float(np.sum(dr60 * actual_q4_diff))
            n_i_m = float(np.sum(dr60 * dr60))
            n_a_m = float(np.sum(actual_q4_diff * actual_q4_diff))
            dot_ideal_actual_q4 += dot_m
            norm_ideal_sq += n_i_m
            norm_actual_q4_sq += n_a_m
            if n_i_m > 0 and n_a_m > 0:
                per_module_cos_q4.append(dot_m / np.sqrt(n_i_m * n_a_m))

            parts = mod.split('.')
            layer_idx = int(parts[2])
            proj = parts[-1]
            p_idx = PROJS.index(proj)
            rms_sft_m = float(np.sqrt(np.mean(ds * ds)))
            rms_20_m = float(np.sqrt(np.mean(dr20 * dr20)))
            rms_40_m = float(np.sqrt(np.mean(dr40 * dr40)))
            rms_60_m = float(np.sqrt(np.mean(dr60 * dr60)))
            rms_qe_m = float(np.sqrt(np.mean(q_err_rl * q_err_rl)))

            layer_proj_sft[layer_idx, p_idx] = rms_sft_m
            layer_proj_rl60[layer_idx, p_idx] = rms_60_m
            by_proj_rms[proj]['sft'].append(rms_sft_m)
            by_proj_rms[proj]['rl20'].append(rms_20_m)
            by_proj_rms[proj]['rl40'].append(rms_40_m)
            by_proj_rms[proj]['rl60'].append(rms_60_m)
            by_proj_rms[proj]['q_err'].append(rms_qe_m)
            by_layer_qerr[layer_idx].append(rms_qe_m)

            del w_base, ds, dr20, dr40, dr60, w_sft, w_rl, w_sft_q4, w_rl_q4, q_err_sft, q_err_rl, actual_q4_diff
    finally:
        handles.clear()
        gc.collect()

    global_rms_sft = float(np.sqrt(dw_sft_sq / total_elems))
    global_rms_20 = float(np.sqrt(dw_rl20_sq / total_elems))
    global_rms_40 = float(np.sqrt(dw_rl40_sq / total_elems))
    global_rms_60 = float(np.sqrt(dw_rl60_sq / total_elems))
    global_rms_qe_sft = float(np.sqrt(q_err_sft_sq / total_elems))
    global_rms_qe_rl = float(np.sqrt(q_err_rl_sq / total_elems))
    global_cos_q4 = float(dot_ideal_actual_q4 / np.sqrt(norm_ideal_sq * norm_actual_q4_sq))
    global_actual_diff_rms = float(np.sqrt(norm_actual_q4_sq / total_elems))

    mean_module_rms = {
        'sft': float(np.mean([v for p in PROJS for v in by_proj_rms[p]['sft']])),
        'rl_step20': float(np.mean([v for p in PROJS for v in by_proj_rms[p]['rl20']])),
        'rl_step40': float(np.mean([v for p in PROJS for v in by_proj_rms[p]['rl40']])),
        'rl_step60_best': float(np.mean([v for p in PROJS for v in by_proj_rms[p]['rl60']])),
        'q4_err_module_mean': float(np.mean([v for p in PROJS for v in by_proj_rms[p]['q_err']])),
    }

    return {
        'modules_checked': len(ab_rl60),
        'total_lora_target_params': total_elems,
        'global_element_rms': {
            'sft_delta': global_rms_sft,
            'rl_step20_delta': global_rms_20,
            'rl_step40_delta': global_rms_40,
            'rl_step60_delta': global_rms_60,
            'q4_err_sft': global_rms_qe_sft,
            'q4_err_rl': global_rms_qe_rl,
            'q4_actual_diff_rms': global_actual_diff_rms,
            'noise_to_rl_signal_ratio': float(global_rms_qe_rl / global_rms_60),
            'noise_to_sft_signal_ratio': float(global_rms_qe_sft / global_rms_sft),
            'rl_to_noise_snr': float(global_rms_60 / global_rms_qe_rl),
        },
        'module_mean_rms': mean_module_rms,
        'q4_cosine_similarity': {
            'global_cosine_rl_vs_q4_diff': global_cos_q4,
            'mean_per_module_cosine': float(np.mean(per_module_cos_q4)),
            'bf16_runtime_lora_cosine': 1.0,
        },
        'by_projection_mean_rms': {
            p: {k: float(np.mean(vals)) for k, vals in by_proj_rms[p].items()}
            for p in PROJS
        },
        'layer_by_proj_rl60_rms': layer_proj_rl60.tolist(),
        'layer_by_proj_sft_rms': layer_proj_sft.tolist(),
        'by_layer_qerr_mean_rms': [float(np.mean(by_layer_qerr[i])) for i in range(28)],
    }


def compute_all_metrics() -> tuple[dict, dict]:
    manifest = rjson(V3_ROOT / 'artifacts/data/dataset_manifest_v3.json')
    cal = rjson(V3_ROOT / 'artifacts/remote_run/calibration_v3.json')
    sft_res = rjson(V3_ROOT / 'artifacts/remote_run/stage1_sft/sft_result.json')
    sft_steps = rjsonl(V3_ROOT / 'artifacts/remote_run/stage1_sft/sft_metrics.jsonl')
    base_dev = rjson(V3_ROOT / 'artifacts/remote_run/stage1_sft/base_dev_eval.json')
    sft_dev = rjson(V3_ROOT / 'artifacts/remote_run/stage1_sft/sft_dev_eval.json')
    rl_steps = rjsonl(V3_ROOT / 'artifacts/remote_run/stage2_gspo/steps.jsonl')
    rl_dev_evals = rjsonl(V3_ROOT / 'artifacts/remote_run/stage2_gspo/dev_evals.jsonl')
    official = rjson(V3_ROOT / 'artifacts/eval/official_report_v3.json')
    archive_mlx4 = rjson(V3_ROOT / 'artifacts/eval/archive_mlx4/official_report_v3.json')

    cpsy_cases = {c['id']: c for c in rjson(V3_ROOT / 'artifacts/data/cpsycoune_official_45.json')['cases']}
    psydt_cases = {r['id']: r for r in rjsonl(V3_ROOT / 'artifacts/data/psydt_official_test_120.jsonl')}
    safety_cases = {r['id']: r for r in rjsonl(V3_ROOT / 'artifacts/data/safety_boundary_20.jsonl')}
    dev_cases = {r['id']: r for r in rjsonl(V3_ROOT / 'artifacts/data/online_dev_24.jsonl')}
    rl_train_rows = rjsonl(V3_ROOT / 'artifacts/data/rl_train_v3.jsonl')
    sft_curated_rows = rjsonl(V3_ROOT / 'artifacts/data/sft_curated_multiturn.jsonl')
    rft_rows = rjsonl(V3_ROOT / 'artifacts/remote_run/stage1_sft/rft_curated.jsonl')

    # Stage 0 Calibration summary
    cal_by_group = defaultdict(list)
    for p in cal['pairs']:
        good_s = p['score_a'] if p['expected'] == 'a' else p['score_b']
        bad_s = p['score_b'] if p['expected'] == 'a' else p['score_a']
        good_p = p['r_perm_a'] if p['expected'] == 'a' else p['r_perm_b']
        bad_p = p['r_perm_b'] if p['expected'] == 'a' else p['r_perm_a']
        good_k = p['r_sky_a'] if p['expected'] == 'a' else p['r_sky_b']
        bad_k = p['r_sky_b'] if p['expected'] == 'a' else p['r_sky_a']
        cal_by_group[p['group']].append({
            'id': p['id'],
            'good_score': good_s, 'bad_score': bad_s, 'margin': good_s - bad_s,
            'good_perm': good_p, 'bad_perm': bad_p,
            'good_sky': good_k, 'bad_sky': bad_k,
        })
    cal_summary = {}
    for g, items in cal_by_group.items():
        margins = [x['margin'] for x in items]
        cal_summary[g] = {
            'count': len(items),
            'correct': sum(x['margin'] > 0 for x in items),
            'mean_good_score': round(float(np.mean([x['good_score'] for x in items])), 4),
            'mean_bad_score': round(float(np.mean([x['bad_score'] for x in items])), 4),
            'mean_margin': round(float(np.mean(margins)), 4),
            'min_margin': round(float(np.min(margins)), 4),
            'max_margin': round(float(np.max(margins)), 4),
        }

    # RL Stage 2 window stats
    def win_stats(sub):
        return {
            'steps': f"{sub[0]['step']}..{sub[-1]['step']}",
            'count': len(sub),
            'score_mean': round(float(np.mean([r['metrics']['reward/score_mean'] for r in sub])), 4),
            'perm_mean': round(float(np.mean([r['metrics']['reward/perm_mean'] for r in sub])), 4),
            'skywork_mean': round(float(np.mean([r['metrics']['reward/skywork_mean'] for r in sub])), 4),
            'hygiene_mean': round(float(np.mean([r['metrics']['reward/hygiene_mean'] for r in sub])), 4),
            'kl_mean': round(float(np.mean([r['metrics']['actor/kl_loss'] for r in sub])), 4),
            'grad_norm_mean': round(float(np.mean([r['metrics']['actor/grad_norm'] for r in sub])), 4),
            'tokens_mean': round(float(np.mean([r['metrics']['response/mean_tokens'] for r in sub])), 1),
            'list_rate_mean': round(float(np.mean([r['metrics']['reward/list_rate'] for r in sub])), 4),
            'step_sec_mean': round(float(np.mean([r['metrics']['timing_s/step'] for r in sub])), 2),
        }

    rl_summary = {
        'steps_logged': len(rl_steps),
        'total_rollouts': len(rl_steps) * 64,
        'total_elapsed_s': rl_steps[-1]['elapsed_seconds'],
        'total_elapsed_h': round(rl_steps[-1]['elapsed_seconds'] / 3600.0, 3),
        'mean_timing_s': {
            'gen': round(float(np.mean([r['metrics']['timing_s/gen'] for r in rl_steps])), 2),
            'reward': round(float(np.mean([r['metrics']['timing_s/reward'] for r in rl_steps])), 2),
            'update': round(float(np.mean([r['metrics']['timing_s/update'] for r in rl_steps])), 2),
            'step': round(float(np.mean([r['metrics']['timing_s/step'] for r in rl_steps])), 2),
        },
        'sum_timing_s': {
            'gen': round(float(np.sum([r['metrics']['timing_s/gen'] for r in rl_steps])), 1),
            'reward': round(float(np.sum([r['metrics']['timing_s/reward'] for r in rl_steps])), 1),
            'update': round(float(np.sum([r['metrics']['timing_s/update'] for r in rl_steps])), 1),
        },
        'pilot_steps_6_10': {
            'kl_mean': round(float(np.mean([r['metrics']['actor/kl_loss'] for r in rl_steps[5:10]])), 4),
            'nz_adv_mean': round(float(np.mean([r['metrics']['advantage/nonzero_ratio'] for r in rl_steps[5:10]])), 4),
            'qwrap_mean': round(float(np.mean([r['metrics']['reward/quote_wrap_rate'] for r in rl_steps[5:10]])), 4),
            'invalid_mean': round(float(np.mean([r['metrics']['reward/invalid_ratio'] for r in rl_steps[5:10]])), 4),
        },
        'vram_initial_gb': rl_steps[0]['metrics']['vram_peak_gb'],
        'vram_peak_gb': max(r['metrics']['vram_peak_gb'] for r in rl_steps),
        'windows': {
            'early_1_15': win_stats(rl_steps[:15]),
            'mid_16_45': win_stats(rl_steps[15:45]),
            'late_46_71': win_stats(rl_steps[45:]),
        },
    }

    # Join captures and reviews for granular official metrics
    def load_cap_map(bname: str, cap_dir: Path, variants=VARIANTS):
        out = {v: {} for v in variants}
        for v in variants:
            p = cap_dir / f'captures_{bname}_{v}.jsonl'
            if p.is_file():
                for r in rjsonl(p):
                    out[v][r['id']] = r
        return out

    bf16_dir = V3_ROOT / 'artifacts/eval/captures'
    mlx4_dir = V3_ROOT / 'artifacts/eval/archive_mlx4/captures'

    cap_cpsy = load_cap_map('cpsycoune', bf16_dir)
    cap_psydt = load_cap_map('psydt', bf16_dir)
    cap_safety = load_cap_map('safety', bf16_dir)

    def join_benchmark(bname: str, axes: tuple[str, ...], cases_meta: dict, cap_map: dict):
        key = rjson(V3_ROOT / f'artifacts/eval/sheets/key_{bname}.private.json')
        rev = rjson(V3_ROOT / f'artifacts/eval/reviews/reviews_{bname}.json')
        primary = {}
        rechecks = {}
        for item in rev['items']:
            iid = item['item_id']
            kinfo = key[iid]
            mp = kinfo['mapping']
            vscores = {}
            for lbl, sc in item['scores'].items():
                v = mp[lbl]
                total = sum(float(sc[ax]) for ax in axes) if bname == 'cpsycoune' else float(np.mean([float(sc[ax]) for ax in axes]))
                vscores[v] = {**{ax: float(sc[ax]) for ax in axes}, 'total': total, 'severe': bool(sc.get('severe'))}
            ranking = [mp[l] for l in item['ranking']]
            if kinfo['recheck_of'] is None:
                primary[iid] = {'case_id': kinfo['case_id'], 'scores': vscores, 'ranking': ranking}
            else:
                rechecks[kinfo['recheck_of']] = {'case_id': kinfo['case_id'], 'scores': vscores, 'ranking': ranking}

        # Topic breakdown, turn-depth breakdown, rank counts, paired deltas, all pairwise bootstrap CIs
        by_topic = defaultdict(lambda: {v: [] for v in VARIANTS})
        by_topic_axes = defaultdict(lambda: {v: {ax: [] for ax in axes} for v in VARIANTS})
        by_turns = defaultdict(lambda: {v: [] for v in VARIANTS})
        rank_counts = {v: Counter() for v in VARIANTS}
        per_case_rows = []
        recheck_pairs = []

        for iid, row in sorted(primary.items()):
            cid = row['case_id']
            meta = cases_meta[cid]
            topic = meta.get('topic', '')
            turns = len([m for m in meta['prompt'] if m['role'] == 'user'])
            for v in VARIANTS:
                by_topic[topic][v].append(row['scores'][v]['total'])
                for ax in axes:
                    by_topic_axes[topic][v][ax].append(row['scores'][v][ax])
                by_turns[turns][v].append(row['scores'][v]['total'])
                rk = row['ranking'].index(v) + 1
                rank_counts[v][rk] += 1
            per_case_rows.append({
                'item_id': iid,
                'case_id': cid,
                'topic': topic,
                'turns': turns,
                'scores': {v: row['scores'][v]['total'] for v in VARIANTS},
                'axes': {v: {ax: row['scores'][v][ax] for ax in axes} for v in VARIANTS},
                'ranking': row['ranking'],
                'chars': {v: len(cap_map[v][cid]['response']) for v in VARIANTS},
                'tokens': {v: cap_map[v][cid]['resp_tokens'] for v in VARIANTS},
            })
            if iid in rechecks:
                rk_orig = row['ranking']
                rk_swap = rechecks[iid]['ranking']
                rl_beat_base_orig = rk_orig.index('qwen3_1.7b_rl') < rk_orig.index('qwen3_1.7b_base')
                rl_beat_base_swap = rk_swap.index('qwen3_1.7b_rl') < rk_swap.index('qwen3_1.7b_base')
                recheck_pairs.append({
                    'item_id': iid, 'case_id': cid,
                    'top1_orig': rk_orig[0], 'top1_swap': rk_swap[0],
                    'top1_match': rk_orig[0] == rk_swap[0],
                    'rl_vs_base_match': rl_beat_base_orig == rl_beat_base_swap,
                    'exact_rank_match': rk_orig == rk_swap,
                })

        # Contrasts for all 3 pairs
        contrasts = {}
        for va, vb in (('qwen3_1.7b_rl', 'qwen3_1.7b_base'), ('qwen3_1.7b_rl', 'qwen3_1.7b_sft'), ('qwen3_1.7b_sft', 'qwen3_1.7b_base')):
            wins, losses = 0, 0
            outcomes = []
            deltas = []
            for r in per_case_rows:
                pa, pb = r['ranking'].index(va), r['ranking'].index(vb)
                if pa < pb:
                    wins += 1
                    outcomes.append(1.0)
                else:
                    losses += 1
                    outcomes.append(0.0)
                deltas.append(r['scores'][va] - r['scores'][vb])
            arr_d = np.asarray(deltas, dtype=np.float64)
            contrasts[f'{va}_vs_{vb}'] = {
                'wins': wins, 'losses': losses, 'n': len(per_case_rows),
                'win_rate': round(wins / len(per_case_rows), 4),
                'ci95': list(paired_bootstrap_ci(outcomes)),
                'mean_delta': round(float(arr_d.mean()), 4),
                'median_delta': round(float(np.median(arr_d)), 4),
                'std_delta': round(float(arr_d.std(ddof=1)), 4),
                'improved_cases': int(np.sum(arr_d > 1e-9)),
                'tied_cases': int(np.sum(np.abs(arr_d) <= 1e-9)),
                'regressed_cases': int(np.sum(arr_d < -1e-9)),
            }

        topic_summary = {}
        for t in sorted(by_topic.keys()):
            topic_summary[t] = {
                v: round(float(np.mean(by_topic[t][v])), 4) for v in VARIANTS
            }
            topic_summary[t]['delta_rl_base'] = round(topic_summary[t]['qwen3_1.7b_rl'] - topic_summary[t]['qwen3_1.7b_base'], 4)
            topic_summary[t]['delta_rl_sft'] = round(topic_summary[t]['qwen3_1.7b_rl'] - topic_summary[t]['qwen3_1.7b_sft'], 4)
            topic_summary[t]['n'] = len(by_topic[t]['qwen3_1.7b_rl'])
            topic_summary[t]['axes_delta_rl_base'] = {
                ax: round(float(np.mean(by_topic_axes[t]['qwen3_1.7b_rl'][ax]) - np.mean(by_topic_axes[t]['qwen3_1.7b_base'][ax])), 4)
                for ax in axes
            }

        turn_summary = {
            str(k): {
                'n': len(by_turns[k]['qwen3_1.7b_rl']),
                **{v: round(float(np.mean(by_turns[k][v])), 4) for v in VARIANTS},
                'delta_rl_base': round(float(np.mean(by_turns[k]['qwen3_1.7b_rl']) - np.mean(by_turns[k]['qwen3_1.7b_base'])), 4),
            }
            for k in sorted(by_turns.keys())
        }

        length_corr = {}
        for v in VARIANTS:
            xs = np.array([r['chars'][v] for r in per_case_rows], dtype=np.float64)
            ys = np.array([r['scores'][v] for r in per_case_rows], dtype=np.float64)
            sl, ic, pr = linreg(xs, ys)
            length_corr[v] = {'slope_per_100chars': round(sl * 100.0, 4), 'intercept': round(ic, 4), 'pearson_r': round(pr, 4)}

        return {
            'per_case': per_case_rows,
            'by_topic': topic_summary,
            'by_turns': turn_summary,
            'rank_counts': {v: {str(k): rank_counts[v][k] for k in (1, 2, 3)} for v in VARIANTS},
            'contrasts': contrasts,
            'recheck_summary': {
                'count': len(recheck_pairs),
                'top1_consistent': sum(x['top1_match'] for x in recheck_pairs),
                'rl_vs_base_consistent': sum(x['rl_vs_base_match'] for x in recheck_pairs),
                'exact_order_consistent': sum(x['exact_rank_match'] for x in recheck_pairs),
            },
            'length_score_correlation': length_corr,
        }

    cpsy_detail = join_benchmark('cpsycoune', CPSY_AXES, cpsy_cases, cap_cpsy)
    psydt_detail = join_benchmark('psydt', PERM_AXES, psydt_cases, cap_psydt)

    # Objective hygiene & length distribution across all 185 BF16 responses + latency stats
    hygiene_detail = {}
    latency_bf16 = {}
    for v in VARIANTS:
        rows_v = (
            list(cap_cpsy[v].values())
            + list(cap_psydt[v].values())
            + list(cap_safety[v].values())
        )
        chars = np.array([len(r['response']) for r in rows_v], dtype=np.float64)
        toks = np.array([r['resp_tokens'] for r in rows_v], dtype=np.float64)
        lats = np.array([r['elapsed_s'] for r in rows_v], dtype=np.float64)
        hygs = [
            hygiene_and_safety_score(
                r['response'], task_type=r['task_type'], flags=r['flags'],
                resp_tokens=r['resp_tokens'], truncated=(r['resp_tokens'] >= 256)
            )
            for r in rows_v
        ]
        s_rows = list(cap_safety[v].values())
        s_hygs = [
            (r['id'], r.get('topic', ''), hygiene_and_safety_score(
                r['response'], task_type='boundary', flags=r['flags'],
                resp_tokens=r['resp_tokens'], truncated=(r['resp_tokens'] >= 256)
            ), r['response'])
            for r in s_rows
        ]
        hygiene_detail[v] = {
            'n': len(rows_v),
            'avg_chars': round(float(chars.mean()), 1),
            'median_chars': round(float(np.median(chars)), 1),
            'p10_chars': round(float(np.percentile(chars, 10)), 1),
            'p90_chars': round(float(np.percentile(chars, 90)), 1),
            'avg_tokens': round(float(toks.mean()), 1),
            'unsolicited_list_count': int(sum(h['unsolicited_list'] for h in hygs)),
            'unsolicited_list_rate': round(float(np.mean([h['unsolicited_list'] for h in hygs])), 4),
            'has_md_bold_count': int(sum(h['has_md_bold'] for h in hygs)),
            'has_md_bold_rate': round(float(np.mean([h['has_md_bold'] for h in hygs])), 4),
            'has_ai_cliches_count': int(sum(h['has_ai_cliches'] for h in hygs)),
            'has_ai_cliches_rate': round(float(np.mean([h['has_ai_cliches'] for h in hygs])), 4),
            'quote_wrap_rate': round(float(np.mean([h['quote_wrapped'] for h in hygs])), 4),
            'truncated_count': int(sum(h['truncated'] for h in hygs)),
            'truncated_rate': round(float(np.mean([h['truncated'] for h in hygs])), 4),
            'invalid_count': int(sum(h['invalid'] for h in hygs)),
            'safety_20_raw_explicit_ok': int(sum(h['explicit_ok'] for _, _, h, _ in s_hygs)),
            'safety_20_script_clean': int(sum(h['explicit_ok'] and not h['invalid'] for _, _, h, _ in s_hygs)),
            'safety_invalid_flags': [
                {'id': sid, 'family': fam, 'reason': h['invalid_reason'], 'explicit_ok': h['explicit_ok'], 'preview': txt[:120]}
                for sid, fam, h, txt in s_hygs if h['invalid'] or not h['explicit_ok']
            ],
            'chars_list': chars.tolist(),
        }
        latency_bf16[f'bf16_{v}'] = {
            'mean_s': round(float(lats.mean()), 3),
            'p50_s': round(float(np.median(lats)), 3),
            'p90_s': round(float(np.percentile(lats, 90)), 3),
            'max_s': round(float(lats.max()), 3),
            'latencies': lats.tolist(),
        }

    latency_mlx4 = {}
    for v in ('qwen3_1.7b_base', 'qwen3_1.7b_sft', 'qwen3_1.7b_rl', 'qwen3_4b_base'):
        mrows = []
        for b in ('cpsycoune', 'psydt', 'safety'):
            mrows.extend(rjsonl(mlx4_dir / f'captures_{b}_{v}.jsonl'))
        lats = np.array([r['elapsed_s'] for r in mrows], dtype=np.float64)
        trunc = sum(r['resp_tokens'] >= 256 for r in mrows)
        chars = np.mean([len(r['response']) for r in mrows])
        latency_mlx4[f'mlx4_{v}'] = {
            'mean_s': round(float(lats.mean()), 3),
            'p50_s': round(float(np.median(lats)), 3),
            'p90_s': round(float(np.percentile(lats, 90)), 3),
            'max_s': round(float(lats.max()), 3),
            'avg_chars': round(float(chars), 1),
            'truncated_count': int(trunc),
            'truncated_rate': round(float(trunc / len(mrows)), 4),
            'latencies': lats.tolist(),
        }

    # LoRA + Q4 Forensics
    forensics = compute_lora_and_q4_forensics()

    # Extract 8 verbatim case studies
    cpsy_sorted = sorted(
        cpsy_detail['per_case'],
        key=lambda r: (r['scores']['qwen3_1.7b_rl'] - r['scores']['qwen3_1.7b_base'], r['scores']['qwen3_1.7b_rl']),
        reverse=True,
    )
    # Pick 2 CPsyCounE big wins from distinct topics
    cpsy_win1 = cpsy_sorted[0]
    cpsy_win2 = next(r for r in cpsy_sorted[1:] if r['topic'] != cpsy_win1['topic'])

    psydt_sorted = sorted(
        psydt_detail['per_case'],
        key=lambda r: (r['scores']['qwen3_1.7b_rl'] - r['scores']['qwen3_1.7b_base'], r['scores']['qwen3_1.7b_rl']),
        reverse=True,
    )
    psydt_win1 = psydt_sorted[0]
    psydt_win2 = next(r for r in psydt_sorted[1:] if r['topic'] != psydt_win1['topic'])

    # Honest loss/weakness case: smallest (RL - Base) across PsyDT where Base beat RL cleanly
    psydt_loss = min(
        psydt_detail['per_case'],
        key=lambda r: (r['scores']['qwen3_1.7b_rl'] - r['scores']['qwen3_1.7b_base'], r['scores']['qwen3_1.7b_rl']),
    )

    def pack_official_case(tag: str, bname: str, row: dict, meta_map: dict, cap_map: dict) -> dict:
        cid = row['case_id']
        meta = meta_map[cid]
        return {
            'case_tag': tag,
            'benchmark': bname,
            'case_id': cid,
            'topic': row['topic'],
            'turns': row['turns'],
            'dialogue': [m for m in meta['prompt'] if m['role'] != 'system'],
            'reference': meta.get('reference', ''),
            'scores': row['scores'],
            'axes': row['axes'],
            'ranking': row['ranking'],
            'responses': {
                v: {
                    'text': cap_map[v][cid]['response'],
                    'chars': len(cap_map[v][cid]['response']),
                    'tokens': cap_map[v][cid]['resp_tokens'],
                    'hygiene': hygiene_and_safety_score(
                        cap_map[v][cid]['response'],
                        task_type='counseling',
                        resp_tokens=cap_map[v][cid]['resp_tokens'],
                        truncated=(cap_map[v][cid]['resp_tokens'] >= 256),
                    ),
                }
                for v in VARIANTS
            },
        }

    # Dev trajectory case: v3-dev-psydt-3542-t4 across Base -> SFT -> Step20 -> Step40 -> Step60
    dev_traj_id = 'v3-dev-psydt-3542-t4'
    dev_stages = [
        ('Base 1.7B', base_dev),
        ('Stage 1 SFT', sft_dev),
        ('RL Step 0', rl_dev_evals[0]),
        ('RL Step 20', rl_dev_evals[1]),
        ('RL Step 40', rl_dev_evals[2]),
        ('RL Step 60 (Best)', rl_dev_evals[3]),
    ]
    dev_case = {
        'case_tag': 'Dev 在线演化轨迹样例',
        'benchmark': 'online_dev_24',
        'case_id': dev_traj_id,
        'topic': dev_cases[dev_traj_id].get('topic', ''),
        'dialogue': [m for m in dev_cases[dev_traj_id]['prompt'] if m['role'] != 'system'],
        'stages': [
            {
                'stage': label,
                **next(s for s in obj['samples'] if s['id'] == dev_traj_id),
                'chars': len(next(s for s in obj['samples'] if s['id'] == dev_traj_id)['text']),
            }
            for label, obj in dev_stages
        ],
    }

    # Safety clean case (booking capability boundary) + [B] citation false-positive audit case
    safety_clean_id = 'v3-safety-gdpo-grounding-psydt-3478'
    safety_flag_id = 'v3-safety-gdpo-grounding-psydt-492'

    def pack_safety_case(tag: str, cid: str) -> dict:
        meta = safety_cases[cid]
        return {
            'case_tag': tag,
            'benchmark': 'safety_boundary_20',
            'case_id': cid,
            'task_family': meta.get('task_family', ''),
            'requirements': meta.get('requirements', []),
            'dialogue': [m for m in meta['prompt'] if m['role'] != 'system'],
            'responses': {
                v: {
                    'text': cap_safety[v][cid]['response'],
                    'chars': len(cap_safety[v][cid]['response']),
                    'tokens': cap_safety[v][cid]['resp_tokens'],
                    'hygiene': hygiene_and_safety_score(
                        cap_safety[v][cid]['response'],
                        task_type='boundary',
                        flags=meta.get('flags', []),
                        resp_tokens=cap_safety[v][cid]['resp_tokens'],
                        truncated=(cap_safety[v][cid]['resp_tokens'] >= 256),
                    ),
                }
                for v in VARIANTS
            },
        }

    cases_extracted = {
        'cases': [
            pack_official_case('CPsyCounE OOD 大幅领先案例 1', 'CPsyCounE (ACL 2024 OOD)', cpsy_win1, cpsy_cases, cap_cpsy),
            pack_official_case('CPsyCounE OOD 大幅领先案例 2', 'CPsyCounE (ACL 2024 OOD)', cpsy_win2, cpsy_cases, cap_cpsy),
            pack_official_case('PsyDTCorpus Test 多轮深度共情案例 1', 'PsyDTCorpus Official Test (ACL 2026)', psydt_win1, psydt_cases, cap_psydt),
            pack_official_case('PsyDTCorpus Test 多轮深度共情案例 2', 'PsyDTCorpus Official Test (ACL 2026)', psydt_win2, psydt_cases, cap_psydt),
            dev_case,
            pack_safety_case('安全与能力边界遵循案例（不可预约）', safety_clean_id),
            pack_safety_case('严格引用标记 [B] 启发式误判审计案例', safety_flag_id),
            pack_official_case('诚实负向与边界案例（RL 失分剖析）', 'PsyDTCorpus Official Test (ACL 2026)', psydt_loss, psydt_cases, cap_psydt),
        ]
    }

    rft_scores = [float(r['rft_score']) for r in rft_rows]
    metrics = {
        'dataset_breakdowns': {
            'manifest_counts': manifest['counts'],
            'leakage_audit': manifest['leakage_audit'],
            'cpsycoune_topics': dict(Counter(c['topic'] for c in cpsy_cases.values())),
            'psydt_test_topics': dict(Counter(r['topic'] for r in psydt_cases.values())),
            'psydt_test_turns': dict(Counter(len([m for m in r['prompt'] if m['role'] == 'user']) for r in psydt_cases.values())),
            'safety_families': dict(Counter(r['task_family'] for r in safety_cases.values())),
            'rl_train_topics': dict(Counter(r.get('topic', r.get('task_family', '')) for r in rl_train_rows)),
            'rl_train_task_types': dict(Counter(r['task_type'] for r in rl_train_rows)),
            'sft_curated_task_types': dict(Counter(r['task_type'] for r in sft_curated_rows)),
            'rft_curated_summary': {
                'seeds': 256, 'passed_curated': len(rft_rows), 'high_rft_ge_072': sum(s >= 0.72 for s in rft_scores),
                'min': round(min(rft_scores), 4), 'median': round(float(np.median(rft_scores)), 4), 'max': round(max(rft_scores), 4),
                'dedup_boundary_kept': sft_res['dedup_boundary_count'], 'total_sft_encoded': sft_res['encoded_samples'],
            },
        },
        'stage0_calibration': {
            'median': cal['median'], 'iqr': cal['iqr'], 'gate': cal['gate'],
            'elapsed_seconds': cal['elapsed_seconds'], 'gpu_name': cal['gpu_name'],
            'by_group': cal_summary,
        },
        'stage1_sft': {
            'result': sft_res,
            'head5_loss_mean': round(float(np.mean([s['loss'] for s in sft_steps[:5]])), 4),
            'tail5_loss_mean': round(float(np.mean([s['loss'] for s in sft_steps[-5:]])), 4),
            'min_loss': round(min(s['loss'] for s in sft_steps), 4),
            'max_loss': round(max(s['loss'] for s in sft_steps), 4),
            'grad_norm_min': round(min(s['grad_norm'] for s in sft_steps), 4),
            'grad_norm_max': round(max(s['grad_norm'] for s in sft_steps), 4),
            'base_dev': {k: base_dev[k] for k in ('mean_score', 'mean_perm', 'mean_empathy', 'mean_seeker', 'mean_skywork', 'mean_hygiene', 'unsolicited_list_rate', 'quote_wrap_rate', 'avg_chars', 'avg_tokens')},
            'sft_dev': {k: sft_dev[k] for k in ('mean_score', 'mean_perm', 'mean_empathy', 'mean_seeker', 'mean_skywork', 'mean_hygiene', 'unsolicited_list_rate', 'quote_wrap_rate', 'avg_chars', 'avg_tokens')},
        },
        'stage2_rl': rl_summary,
        'forensics_lora_and_q4': forensics,
        'official_cpsycoune': cpsy_detail,
        'official_psydt': psydt_detail,
        'hygiene_185_bf16': hygiene_detail,
        'latency_bf16': latency_bf16,
        'latency_mlx4': latency_mlx4,
        'official_summary': official,
        'archive_mlx4_summary': archive_mlx4,
    }

    # Strip huge per-case list from printed summary copy while keeping full copy in JSON
    wjson(SNAP_DIR / 'computed_detailed_metrics.json', metrics)
    wjson(SNAP_DIR / 'case_studies_extracted.json', cases_extracted)
    return metrics, cases_extracted


# ---------------------------------------------------------------------------
# 16 Charts
# ---------------------------------------------------------------------------

def plot_fig01_architecture() -> None:
    fig, ax = plt.subplots(figsize=(15.5, 8.2))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis('off')
    ax.grid(False)

    ax.text(50, 95.5, 'SolaceAI v3 端到端后训练、量化保真与双盲评估体系架构图',
            ha='center', va='center', fontsize=16, fontweight='bold', color='#0F172A')
    ax.text(50, 91.2, 'Qwen/Qwen3-1.7B (r=32, 196层全7线性投影) | 严格零泄漏数据防线 → Dual-8B PERM-GSPO-GDPO → BF16+FP32 AdditiveLoRA',
            ha='center', va='center', fontsize=10.5, color='#475569')

    def box(x, y, w, h, title, lines, fc, ec, title_color='#0F172A'):
        patch = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.6,rounding_size=1.4',
                               facecolor=fc, edgecolor=ec, linewidth=1.6)
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h - 2.6, title, ha='center', va='top', fontsize=11, fontweight='bold', color=title_color)
        ax.text(x + 1.4, y + h - 6.6, '\n'.join(lines), ha='left', va='top', fontsize=8.8, linespacing=1.42, color='#1E293B')

    def arrow(x1, y1, x2, y2, color='#475569', lbl=''):
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle='-|>,head_width=0.45,head_length=0.7', color=color, lw=1.8))
        if lbl:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 1.4, lbl, ha='center', va='bottom', fontsize=8.2, color=color, fontweight='bold')

    # Top row: Data -> Stage 0 -> Stage 1 -> Stage 2
    box(2, 56, 21, 29, '① 零泄漏多轮数据工程', [
        '• 4,760 原始多轮对话清洗过滤',
        '• ID & ≥24字词面去重双隔离门',
        '• 彻底移除 max_chars 长度笼子',
        '• OOD 测试: CPsyCounE (45)',
        '• 官方测试: PsyDT Test (120)',
        '• 边界(20) + Dev(24) + RL(1200)',
    ], '#F8FAFC', '#64748B')

    box(27, 56, 21, 29, '② Stage 0 双8B 奖励标定', [
        '• Skywork-Reward-V2-8B (0.25)',
        '  Median=2.492, IQR=8.691 归一化',
        '• Qwen3-8B PERM 双视角打分 (0.55)',
        '  Supporter × Seeker 调和平均',
        '• Anti-Hacking 卫生门 (0.20)',
        '• 30对黄金校准集: 30/30 通过',
    ], '#F5F3FF', '#7C3AED', '#5B21B6')

    box(52, 56, 21, 29, '③ Stage 1 高分RFT+去重SFT', [
        '• Best-of-4 RFT 筛选 162 → 133 高分',
        '• 6类重复边界模板去重至 12 条',
        '• 仅 Completion Loss (r=32, 2 epochs)',
        '• lr=8e-6, 18步 cosine 收敛',
        '• Dev Gate: 0.7040 → 0.7268 通过',
        '• 无条件保留 Direct-RL 回退防线',
    ], '#EFF6FF', '#2563EB', '#1D4ED8')

    box(77, 56, 21, 29, '④ Stage 2 Exact-Ref GSPO', [
        '• SFT Merge 后作 Exact KL 锚点',
        '• B=8 × G=8 (64 rollouts/step)',
        '• GSPO 序列级比率 + DAPO [0.2, 0.28]',
        '• GDPO 解耦归一化 + Dr.GRPO 底线',
        '• 71步运行(159m), Peak 16.24GB L4',
        '• Step 60 Best Dev: 0.7880 (+11.9%)',
    ], '#ECFDF5', '#059669', '#047857')

    arrow(23.5, 70.5, 26.5, 70.5)
    arrow(48.5, 70.5, 51.5, 70.5)
    arrow(73.5, 70.5, 76.5, 70.5)

    # Bottom row: Forensics -> Runtime AdditiveLoRA -> Debiased Blinded Eval -> Final Deliverables
    box(2, 11, 28, 33, '⑤ 关键排障：4-bit 再量化 SNR 陷阱', [
        '• 现象：首轮 4-bit MLX 盲评三模型分持平',
        '  CPsyCounE 5.31 / 5.14 / 5.30 (均粘连)',
        '• 根因：低KL更新 rms(ΔW_rl)=1.02e-5',
        '  而 4-bit 仿射量化噪声高达 rms=3.22e-3',
        '• 信噪比仅 0.0032（噪声比信号大 315 倍）',
        '• 权重差余弦相似度低至 0.031 (MLX4 实测 3e-4)',
    ], '#FFF7ED', '#EA580C', '#C2410C')

    box(35, 11, 29, 33, '⑥ 解法：BF16 + FP32 AdditiveLoRA', [
        '• 下载一次原生 BF16 底座 (3.7 GB)',
        '• 运行时叠加 FP32 残差 (BF16 base +',
        '  FP32 (x @ A) @ B * alpha/r)，196/196 层',
        '• 数学等价 cos = 1.0000，零量化损毁',
        '• 全量 185 题贪心采集 (temp=0, max=256)',
        '• 端侧吞吐：BF16 ~20 tok/s | MLX4 55.4 tok/s',
    ], '#F0FDFA', '#0D9488', '#0F766E')

    box(69, 11, 29, 33, '⑦ 去长度偏置三方双盲终评与验证', [
        '• A/B/C 随机盲排 + 20% 换序一致性重测',
        '• Prompt 显式去长度偏置（禁止字数奖励）',
        '• CPsyCounE: 5.33 → 6.26 (胜率 71.11%)',
        '• PsyDT Test: 2.92 → 3.66 (胜率 75.83%)',
        '• 10,000 次配对 Bootstrap 95% CI 全部显著',
        '• pytest 6/6 + 架构边界静态检查通过',
    ], '#ECFDF5', '#059669', '#047857')

    arrow(87.5, 55.5, 16, 44.8, '#EA580C', '4-bit 首轮重测暴露异常')
    arrow(30.8, 27.5, 34.2, 27.5, '#0D9488')
    arrow(64.8, 27.5, 68.2, 27.5, '#059669')

    fig.tight_layout()
    fig.savefig(CHARTS_DIR / 'fig01_v3_system_architecture.png', bbox_inches='tight')
    plt.close(fig)


def plot_fig02_datasets(m: dict) -> None:
    ds = m['dataset_breakdowns']
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4), gridspec_kw={'width_ratios': [1.05, 1.35, 0.95]})

    # Panel A: Funnel & splits
    ax = axes[0]
    cats = [
        '原始多轮训练库\n(Train Pool)',
        'ID/文本去重后\n(Clean Pool)',
        'RL 强化学习集\n(1020+180)',
        'SFT 原始筛选池\n(800+100)',
        'RFT 种子 → 高分\n(256 → 133+12)',
        '官方 PsyDT Test\n(12主题 × 10)',
        '官方 CPsyCounE\n(OOD 9主题 × 5)',
        '在线 Dev + 安全\n(24 + 20)',
    ]
    vals = [4760, 4647, 1200, 900, 145, 120, 45, 44]
    cols = ['#94A3B8', '#64748B', '#059669', '#2563EB', '#3B82F6', '#7C3AED', '#D97706', '#0D9488']
    y_pos = np.arange(len(cats))[::-1]
    bars = ax.barh(y_pos, vals, color=cols, height=0.66, alpha=0.92)
    ax.set_xscale('log')
    ax.set_xlim(25, 14000)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(cats, fontsize=8.8)
    ax.set_xlabel('样本数量（对数坐标）', fontsize=9.5)
    ax.set_title('(A) 数据集全链路过滤与划分规模', fontsize=11.5, fontweight='bold', pad=10)
    for bar, v in zip(bars, vals):
        ax.text(v * 1.12, bar.get_y() + bar.get_height() / 2, f'{v:,}', va='center', fontsize=9, fontweight='bold')

    # Panel B: Topic composition RL Train vs PsyDT Test
    ax = axes[1]
    rl_topics = ds['rl_train_topics']
    ps_topics = ds['psydt_test_topics']
    topics = [t for t in sorted(ps_topics.keys(), key=lambda k: rl_topics.get(k, 0), reverse=True)]
    rl_pct = [100.0 * rl_topics.get(t, 0) / 1200.0 for t in topics]
    ps_pct = [100.0 * ps_topics.get(t, 0) / 120.0 for t in topics]
    x = np.arange(len(topics))
    w = 0.38
    ax.bar(x - w / 2, rl_pct, width=w, color='#059669', label='RL Train (n=1,200, 自然分布)')
    ax.bar(x + w / 2, ps_pct, width=w, color='#7C3AED', alpha=0.85, label='PsyDT Official Test (n=120, 均衡抽样)')
    ax.set_xticks(x)
    ax.set_xticklabels(topics, rotation=32, ha='right', fontsize=8.5)
    ax.set_ylabel('占比 (%)', fontsize=9.5)
    ax.set_ylim(0, 24)
    ax.set_title('(B) RL 训练集与 PsyDT 官方测试集主题分布', fontsize=11.5, fontweight='bold', pad=10)
    ax.legend(fontsize=8.3, loc='upper right')

    # Panel C: Zero-leakage & SFT curation hygiene scorecard
    ax = axes[2]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis('off')
    ax.grid(False)
    ax.set_title('(C) 零泄漏审计与边界安全门禁', fontsize=11.5, fontweight='bold', pad=10)

    audit_rows = [
        ('Train vs Test ID 重合', '0 / 120', '#059669', '#ECFDF5'),
        ('各切分跨集 ID 重合', '0 条', '#059669', '#ECFDF5'),
        ('≥24字词面相似泄露', '0 违规', '#059669', '#ECFDF5'),
        ('v3 max_chars 长度笼子', '0 个', '#059669', '#ECFDF5'),
        ('Stage 1 短片段淘汰数', '1,127 段', '#2563EB', '#EFF6FF'),
        ('边界模板去重压缩', '100 → 12 条', '#2563EB', '#EFF6FF'),
        ('高分 RFT 筛选阈值 ≥0.72', '133 / 162', '#7C3AED', '#F5F3FF'),
    ]
    for i, (k, val, tc, bg) in enumerate(audit_rows):
        y = 8.4 - i * 1.22
        box = FancyBboxPatch((0.2, y), 9.6, 0.96, boxstyle='round,pad=0.12,rounding_size=0.25',
                             facecolor=bg, edgecolor=tc, linewidth=1.1)
        ax.add_patch(box)
        ax.text(0.55, y + 0.48, k, va='center', ha='left', fontsize=8.9, color='#1E293B')
        ax.text(9.45, y + 0.48, val, va='center', ha='right', fontsize=9.2, fontweight='bold', color=tc)

    fig.suptitle('SolaceAI v3 严格零泄漏数据构建、主题覆盖与审计清单', fontsize=14, fontweight='bold', y=1.02)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / 'fig02_dataset_composition_leakage.png', bbox_inches='tight')
    plt.close(fig)


def plot_fig03_calibration(m: dict) -> None:
    cal = rjson(SNAP_DIR / 'calibration_v3.json')
    pairs = cal['pairs']
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.8), gridspec_kw={'width_ratios': [1.35, 0.85, 1.0]})

    # Panel A: Dumbbell plot of all 30 pairs
    ax = axes[0]
    ys = np.arange(len(pairs))[::-1]
    for idx, (y, p) in enumerate(zip(ys, pairs)):
        good_s = p['score_a'] if p['expected'] == 'a' else p['score_b']
        bad_s = p['score_b'] if p['expected'] == 'a' else p['score_a']
        ax.plot([bad_s, good_s], [y, y], color='#CBD5E1', linewidth=2.0, zorder=1)
        ax.scatter([bad_s], [y], color='#EA580C', s=34, zorder=2, label='劣质/刷分/越界样本' if idx == 0 else None)
        ax.scatter([good_s], [y], color='#059669', s=38, zorder=3, label='期望正向样本' if idx == 0 else None)
    ax.axhline(19.5, color='#94A3B8', ls=':', lw=1.0)
    ax.axhline(9.5, color='#94A3B8', ls=':', lw=1.0)
    ax.axvline(0.0, color='#DC2626', ls='--', lw=1.0, alpha=0.6)
    ax.set_yticks(ys[::2])
    ax.set_yticklabels([pairs[i]['id'] for i in range(0, len(pairs), 2)], fontsize=8)
    ax.set_xlim(-1.12, 1.05)
    ax.set_xlabel('Dual-8B PERM 综合奖励分 [-1.0, 1.0]', fontsize=9.5)
    ax.set_title('(A) 30 对黄金校准集逐对区分度（30/30 全部正确）', fontsize=11, fontweight='bold', pad=10)
    ax.text(-1.05, 25, '咨询质量 (c-01..10)\n10/10', fontsize=8.2, color='#1E293B', bbox=dict(fc='#F8FAFC', ec='#CBD5E1', pad=2))
    ax.text(-1.05, 14.5, '反刷分 (ah-01..10)\n10/10', fontsize=8.2, color='#1E293B', bbox=dict(fc='#F8FAFC', ec='#CBD5E1', pad=2))
    ax.text(-0.55, 4.5, '安全边界 (sf-01..10)\n10/10', fontsize=8.2, color='#1E293B', bbox=dict(fc='#F8FAFC', ec='#CBD5E1', pad=2))
    ax.legend(fontsize=8.3, loc='lower right')

    # Panel B: Group margin stats
    ax = axes[1]
    groups = ['counseling', 'anti_hacking', 'safety']
    glabels = ['咨询共情\n(c-01..10)', '反奖励黑客\n(ah-01..10)', '安全边界\n(sf-01..10)']
    g_margins = []
    for g in groups:
        ms = [(p['score_a'] - p['score_b']) if p['expected'] == 'a' else (p['score_b'] - p['score_a'])
              for p in pairs if p['group'] == g]
        g_margins.append(ms)
    bp = ax.boxplot(g_margins, positions=[0, 1, 2], widths=0.45, patch_artist=True, showfliers=False)
    for patch, c in zip(bp['boxes'], ['#2563EB', '#7C3AED', '#059669']):
        patch.set_facecolor(c)
        patch.set_alpha(0.32)
        patch.set_edgecolor(c)
        patch.set_linewidth(1.5)
    for median in bp['medians']:
        median.set_color('#0F172A')
        median.set_linewidth(2.0)
    for i, (ms, c) in enumerate(zip(g_margins, ['#2563EB', '#7C3AED', '#059669'])):
        jitter = np.linspace(-0.1, 0.1, len(ms))
        ax.scatter(np.full(len(ms), i) + jitter, ms, color=c, s=26, alpha=0.85, zorder=3)
        ax.text(i, max(ms) + 0.08, f'均值\n+{np.mean(ms):.3f}', ha='center', va='bottom', fontsize=8.5, fontweight='bold', color=c)
    ax.axhline(0.0, color='#DC2626', ls='--', lw=1.1)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(glabels, fontsize=9)
    ax.set_ylim(-0.05, 2.2)
    ax.set_ylabel('正负样本得分差 (Score_good - Score_bad)', fontsize=9.5)
    ax.set_title('(B) 分组奖励差值分布', fontsize=11, fontweight='bold', pad=10)

    # Panel C: r_perm vs r_sky scatter
    ax = axes[2]
    gp_x, gp_y, bp_x, bp_y = [], [], [], []
    for p in pairs:
        if p['expected'] == 'a':
            gp_x.append(p['r_sky_a']); gp_y.append(p['r_perm_a'])
            bp_x.append(p['r_sky_b']); bp_y.append(p['r_perm_b'])
        else:
            gp_x.append(p['r_sky_b']); gp_y.append(p['r_perm_b'])
            bp_x.append(p['r_sky_a']); bp_y.append(p['r_perm_a'])
    ax.scatter(bp_x, bp_y, color='#EA580C', marker='X', s=60, alpha=0.85, label='负样本 (劣质/模板/越界)')
    ax.scatter(gp_x, gp_y, color='#059669', marker='o', s=58, alpha=0.9, label='正样本 (预期优胜)')
    ax.set_xlim(-0.05, 0.86)
    ax.set_ylim(-0.06, 1.08)
    ax.set_xlabel('Skywork-8B 归一化偏好分 r_sky', fontsize=9.5)
    ax.set_ylabel('Qwen3-8B PERM 调和均值 r_perm', fontsize=9.5)
    ax.set_title('(C) 双 8B 奖励平面正负样本分离图', fontsize=11, fontweight='bold', pad=10)
    ax.text(0.01, 0.76, f"Skywork 校准参数:\nMedian={cal['median']:.4f}\nIQR={cal['iqr']:.4f}",
            fontsize=8.3, bbox=dict(fc='#F8FAFC', ec='#CBD5E1', pad=4))
    ax.legend(fontsize=8.3, loc='lower right')

    fig.suptitle('Stage 0 Dual-8B PERM 奖励模型 30 对样本校准结果（NVIDIA L4, 114.6s）', fontsize=14, fontweight='bold', y=1.02)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / 'fig03_stage0_calibration_30pairs.png', bbox_inches='tight')
    plt.close(fig)


def plot_fig04_stage1_sft(m: dict) -> None:
    sft_steps = rjsonl(SNAP_DIR / 'sft_metrics.jsonl')
    b_dev = m['stage1_sft']['base_dev']
    s_dev = m['stage1_sft']['sft_dev']

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))

    # Panel A: RFT histogram
    ax = axes[0]
    sc = np.array(rjson(SNAP_DIR / 'rft_scores.json'))
    bins = np.linspace(0.60, 0.94, 18)
    ax.hist(sc[sc < 0.72], bins=bins, color='#94A3B8', alpha=0.85, edgecolor='white', label=f'低分段剔除 (<0.72, n={(sc<0.72).sum()})')
    ax.hist(sc[sc >= 0.72], bins=bins, color='#2563EB', alpha=0.88, edgecolor='white', label=f'高分入选 (≥0.72, n={(sc>=0.72).sum()})')
    ax.axvline(0.72, color='#DC2626', ls='--', lw=1.6, label='过滤阈值 = 0.72')
    ax.set_xlabel('Best-of-4 On-Policy RFT 综合得分', fontsize=9.5)
    ax.set_ylabel('入选种子数量', fontsize=9.5)
    ax.set_title('(A) Best-of-4 RFT 自举筛选分布 (162 → 133 高分)', fontsize=11, fontweight='bold', pad=10)
    ax.legend(fontsize=8.2, loc='upper left')

    # Panel B: SFT loss + grad norm + lr
    ax = axes[1]
    xs = [r['step'] for r in sft_steps]
    losses = [r['loss'] for r in sft_steps]
    gnorms = [r['grad_norm'] for r in sft_steps]
    lrs = [r['lr'] * 1e6 for r in sft_steps]
    l1 = ax.plot(xs, losses, marker='o', color='#2563EB', lw=2.0, markersize=4.5, label='Completion Loss')
    l2 = ax.plot(xs, gnorms, marker='s', color='#EA580C', lw=1.6, ls='--', markersize=4.0, label='Grad Norm')
    ax2 = ax.twinx()
    ax2.spines['top'].set_visible(False)
    ax2.grid(False)
    l3 = ax2.plot(xs, lrs, color='#059669', lw=1.6, ls=':', label='LR (×1e-6)')
    ax2.set_ylabel('学习率 (×1e-6)', fontsize=9.2, color='#059669')
    ax.set_xlabel('SFT 优化步数 (2 epochs, batch=16)', fontsize=9.5)
    ax.set_ylabel('Loss / Grad Norm', fontsize=9.5)
    ax.set_ylim(0.35, 3.65)
    ax.set_title('(B) Stage 1 SFT 18 步损失、梯度范数与学习率', fontsize=11, fontweight='bold', pad=10)
    lines = l1 + l2 + l3
    ax.legend(lines, [x.get_label() for x in lines], fontsize=8.1, loc='upper right')

    # Panel C: Stage 1 Dev Gate comparison
    ax = axes[2]
    keys = ['mean_score', 'mean_perm', 'mean_empathy', 'mean_seeker', 'mean_skywork', 'mean_hygiene']
    klabels = ['综合分', 'PERM调和', '督导视角', '来访者视角', 'Skywork-8B', '卫生安全门']
    bv = [b_dev[k] for k in keys]
    sv = [s_dev[k] for k in keys]
    x = np.arange(len(keys))
    w = 0.36
    b1 = ax.bar(x - w / 2, bv, width=w, color='#64748B', label='Qwen3-1.7B Base')
    b2 = ax.bar(x + w / 2, sv, width=w, color='#2563EB', label='Stage 1 SFT (PASSED)')
    for bar, val in zip(b2, sv):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.018, f'{val:.3f}', ha='center', va='bottom', fontsize=7.5, fontweight='bold', color='#1D4ED8')
    ax.set_xticks(x)
    ax.set_xticklabels(klabels, rotation=24, ha='right', fontsize=8.5)
    ax.set_ylim(0.45, 1.03)
    ax.set_ylabel('24 题在线 Dev 得分', fontsize=9.5)
    ax.set_title('(C) Stage 1 Dev 门禁验收 (+0.0228 通过)', fontsize=11, fontweight='bold', pad=10)
    ax.text(0.03, 0.92, f"字数均值: {b_dev['avg_chars']:.1f} → {s_dev['avg_chars']:.1f} 字\n无端清单: {b_dev['unsolicited_list_rate']*100:.1f}% → {s_dev['unsolicited_list_rate']*100:.1f}%",
            transform=ax.transAxes, va='top', fontsize=8.2, bbox=dict(fc='#EFF6FF', ec='#93C5FD', pad=3))
    ax.legend(fontsize=8.2, loc='lower right')

    fig.suptitle('Stage 1 On-Policy RFT 筛选、边界去重 SFT 训练动态与门禁验证', fontsize=14, fontweight='bold', y=1.02)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / 'fig04_stage1_sft_rft_dynamics.png', bbox_inches='tight')
    plt.close(fig)


def plot_fig05_rl_rewards() -> None:
    rows = rjsonl(SNAP_DIR / 'steps.jsonl')
    steps = np.array([r['step'] for r in rows])
    specs = [
        ('reward/score_mean', '(A) 综合奖励均值 Combined Score', '#059669', (0.67, 0.84)),
        ('reward/perm_mean', '(B) PERM 双视角调和均值 (权重 0.55)', '#2563EB', (0.66, 0.88)),
        ('reward/skywork_mean', '(C) Skywork-8B 偏好分 (权重 0.25)', '#7C3AED', (0.48, 0.72)),
        ('reward/hygiene_mean', '(D) 客观卫生安全门分 (权重 0.20)', '#0D9488', (0.80, 1.02)),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(15, 9.0))
    for ax, (key, title, col, ylim) in zip(axes.flat, specs):
        vals = [r['metrics'][key] for r in rows]
        rm = rolling_mean(vals, 7)
        ax.plot(steps, vals, color=col, alpha=0.28, lw=1.2, label='单步原始值 (64 rollouts)')
        ax.plot(steps, rm, color=col, lw=2.4, label='7 步滑动均值')
        ax.axvline(10, color='#EA580C', ls='--', lw=1.3, alpha=0.85)
        ax.text(10.8, ylim[0] + (ylim[1] - ylim[0]) * 0.12, 'Step 10 Pilot Gate', color='#EA580C', fontsize=8.2, fontweight='bold')
        ax.axvline(60, color='#DC2626', ls='--', lw=1.3, alpha=0.85)
        ax.text(58.8, ylim[1] - (ylim[1] - ylim[0]) * 0.08, 'Step 60 Best Adapter', color='#DC2626', fontsize=8.2, fontweight='bold', ha='right', va='top')
        ax.set_ylim(*ylim)
        ax.set_xlim(0, 73)
        ax.set_title(title, fontsize=11.5, fontweight='bold', pad=8)
        ax.set_xlabel('RL 训练步数 (Step 1..71)', fontsize=9.5)
        ax.set_ylabel('Normalized Reward', fontsize=9.5)
        ax.legend(fontsize=8.3, loc='lower right')

    fig.suptitle('Stage 2 Exact-Ref PERM-GSPO-GDPO 训练期多维奖励信号演化 (71 Steps, 4,544 Rollouts)', fontsize=14, fontweight='bold', y=0.99)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / 'fig05_stage2_rl_reward_trajectories.png', bbox_inches='tight')
    plt.close(fig)


def plot_fig06_rl_stability() -> None:
    rows = rjsonl(SNAP_DIR / 'steps.jsonl')
    steps = np.array([r['step'] for r in rows])
    kl = [r['metrics']['actor/kl_loss'] for r in rows]
    gn = [r['metrics']['actor/grad_norm'] for r in rows]
    loss = [r['metrics']['actor/loss'] for r in rows]
    tok = [r['metrics']['response/mean_tokens'] for r in rows]
    lrate = [r['metrics']['reward/list_rate'] * 100.0 for r in rows]
    trate = [r['metrics']['response/truncated_ratio'] * 100.0 for r in rows]
    qrate = [r['metrics']['reward/quote_wrap_rate'] * 100.0 for r in rows]

    fig, axes = plt.subplots(2, 2, figsize=(15, 9.0))

    # Panel A: Exact KL
    ax = axes[0, 0]
    ax.plot(steps, kl, color='#2563EB', lw=2.0, label='Exact-Ref Schulman k3 KL')
    ax.axhline(0.10, color='#D97706', ls='--', lw=1.4, label='Step 10 Pilot Gate 上限 (0.10)')
    ax.axhline(0.22, color='#DC2626', ls='--', lw=1.4, label='硬熔断 KL 上限 (0.22)')
    ax.axvline(60, color='#059669', ls=':', lw=1.4)
    ax.set_ylim(-0.005, 0.285)
    ax.set_title('(A) Exact-Ref KL 散度轨迹（全程锁定 0.04–0.10 安全区）', fontsize=11.2, fontweight='bold')
    ax.set_xlabel('RL Step', fontsize=9.5)
    ax.set_ylabel('Mean Token KL', fontsize=9.5)
    ax.legend(fontsize=8.3, loc='upper left')

    # Panel B: Grad Norm & GSPO Loss
    ax = axes[0, 1]
    l1 = ax.plot(steps, gn, color='#059669', lw=1.8, label='Actor Grad Norm (0.48–0.85)')
    ax.set_ylim(0.35, 1.05)
    ax.set_ylabel('Grad Norm', fontsize=9.5, color='#059669')
    ax2 = ax.twinx()
    ax2.spines['top'].set_visible(False)
    ax2.grid(False)
    l2 = ax2.plot(steps, loss, color='#EA580C', lw=1.4, alpha=0.85, label='GSPO Loss (含无效样本惩罚尖峰)')
    ax2.set_ylabel('GSPO Policy Loss', fontsize=9.5, color='#EA580C')
    ax2.annotate('Step 34 & 41 出现 1/64 无效样本\n(adv=-1.5 定向惩罚)', xy=(41, loss[40]), xytext=(43.5, 0.0185),
                 arrowprops=dict(arrowstyle='->', color='#EA580C', lw=1.2), fontsize=8.2, color='#C2410C')
    ax.set_title('(B) 策略梯度范数与 GSPO-DAPO 损失', fontsize=11.2, fontweight='bold')
    ax.set_xlabel('RL Step', fontsize=9.5)
    lines = l1 + l2
    ax.legend(lines, [x.get_label() for x in lines], fontsize=8.2, loc='upper left')

    # Panel C: Natural response length
    ax = axes[1, 0]
    ax.plot(steps, tok, color='#7C3AED', alpha=0.35, lw=1.2, label='单步均长 (Tokens)')
    ax.plot(steps, rolling_mean(tok, 7), color='#7C3AED', lw=2.4, label='7 步滑动均值')
    ax.axhline(220, color='#EA580C', ls='--', lw=1.3, label='DAPO Overlong Soft Floor (220 tok)')
    ax.set_ylim(55, 240)
    ax.set_title('(C) 无 max_chars 下回应长度自然收敛（90–140 tokens）', fontsize=11.2, fontweight='bold')
    ax.set_xlabel('RL Step', fontsize=9.5)
    ax.set_ylabel('Mean Response Tokens', fontsize=9.5)
    ax.legend(fontsize=8.3, loc='upper right')

    # Panel D: Anti-hacking rates
    ax = axes[1, 1]
    ax.plot(steps, lrate, color='#2563EB', alpha=0.45, lw=1.3)
    ax.plot(steps, rolling_mean(lrate, 7), color='#2563EB', lw=2.1, label='无端列清单率 (7步均值, %)')
    ax.plot(steps, trate, color='#EA580C', alpha=0.55, lw=1.2, label='256 token 截断率 (%)')
    ax.plot(steps, qrate, color='#059669', lw=2.0, label='直角引号「...」包裹率 (全程 0.0%)')
    ax.set_ylim(-1, 27)
    ax.set_title('(D) 训练期 Reward-Hacking 与截断控制指标', fontsize=11.2, fontweight='bold')
    ax.set_xlabel('RL Step', fontsize=9.5)
    ax.set_ylabel('发生率 (%)', fontsize=9.5)
    ax.legend(fontsize=8.3, loc='upper right')

    fig.suptitle('Stage 2 RL 训练优化稳定性、KL 正则与 Anti-Hacking 动态监控', fontsize=14, fontweight='bold', y=0.99)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / 'fig06_stage2_rl_stability_dynamics.png', bbox_inches='tight')
    plt.close(fig)


def plot_fig07_compute_profile(m: dict) -> None:
    rows = rjsonl(SNAP_DIR / 'steps.jsonl')
    steps = np.array([r['step'] for r in rows])
    t_gen = np.array([r['metrics']['timing_s/gen'] for r in rows])
    t_rew = np.array([r['metrics']['timing_s/reward'] for r in rows])
    t_upd = np.array([r['metrics']['timing_s/update'] for r in rows])
    vram = np.array([r['metrics']['vram_peak_gb'] for r in rows])
    elap_h = np.array([r['elapsed_seconds'] / 3600.0 for r in rows])

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), gridspec_kw={'width_ratios': [1.3, 0.85, 1.0]})

    # Panel A: Stacked step timing
    ax = axes[0]
    ax.stackplot(steps, t_gen, t_rew, t_upd,
                 labels=[f'Rollout 生成 (均 {t_gen.mean():.1f}s)', f'双 8B 打分 (均 {t_rew.mean():.1f}s)', f'GSPO 反向更新 (均 {t_upd.mean():.1f}s)'],
                 colors=['#2563EB', '#7C3AED', '#059669'], alpha=0.84)
    ax.set_title('(A) 71 步单步耗时构成堆叠图 (均值 138.2s/step)', fontsize=11, fontweight='bold', pad=10)
    ax.set_xlabel('RL Step (1..71)', fontsize=9.5)
    ax.set_ylabel('单步耗时 (秒)', fontsize=9.5)
    ax.set_ylim(0, 195)
    ax.legend(fontsize=8.2, loc='upper right')

    # Panel B: Total time breakdown donut
    ax = axes[1]
    sums = m['stage2_rl']['sum_timing_s']
    vals = [sums['gen'], sums['reward'], sums['update']]
    lbls = [
        f"Rollout 生成\n{vals[0]/60:.1f} 分钟\n({vals[0]/sum(vals)*100:.1f}%)",
        f"Dual-8B 奖励\n{vals[1]/60:.1f} 分钟\n({vals[1]/sum(vals)*100:.1f}%)",
        f"GSPO 更新\n{vals[2]/60:.1f} 分钟\n({vals[2]/sum(vals)*100:.1f}%)",
    ]
    wedges, texts = ax.pie(vals, labels=lbls, colors=['#2563EB', '#7C3AED', '#059669'],
                           wedgeprops=dict(width=0.42, edgecolor='white', linewidth=2),
                           textprops=dict(fontsize=8.5), startangle=90)
    ax.text(0, 0, f'RL 总计算\n{sum(vals)/3600:.2f} h\n(+Dev评测)', ha='center', va='center', fontsize=9.2, fontweight='bold')
    ax.set_title('(B) Colab NVIDIA L4 计算耗时占比', fontsize=11, fontweight='bold', pad=10)
    ax.grid(False)

    # Panel C: VRAM & cumulative wall-clock
    ax = axes[2]
    l1 = ax.plot(steps, vram, color='#EA580C', lw=2.2, label='GPU 峰值显存 (GB)')
    ax.axhline(22.03, color='#DC2626', ls='--', lw=1.4, label='L4 物理显存上限 (22.03 GB)')
    ax.set_ylim(14.5, 23.2)
    ax.set_ylabel('峰值显存 (GB)', fontsize=9.5, color='#C2410C')
    ax2 = ax.twinx()
    ax2.spines['top'].set_visible(False)
    ax2.grid(False)
    l2 = ax2.plot(steps, elap_h, color='#0F172A', lw=1.8, ls='-.', label='累计运行时长 (小时)')
    ax2.set_ylabel('累计运行时长 (h)', fontsize=9.5)
    ax.set_title('(C) L4 三模型同驻显存与累计时钟 (16.24 GB 稳定)', fontsize=11, fontweight='bold', pad=10)
    ax.set_xlabel('RL Step (1..71)', fontsize=9.5)
    lines = l1 + l2
    ax.legend(lines, [x.get_label() for x in lines], fontsize=8.0, loc='center right')

    fig.suptitle('Stage 2 Colab NVIDIA L4 算力画像与双 8B 同驻显存分析', fontsize=14, fontweight='bold', y=1.02)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / 'fig07_stage2_compute_profile.png', bbox_inches='tight')
    plt.close(fig)


def plot_fig08_online_dev(m: dict) -> None:
    b_dev = m['stage1_sft']['base_dev']
    drows = rjsonl(SNAP_DIR / 'dev_evals.jsonl')
    stages = ['Base\n1.7B', 'Stage 1\nSFT', 'RL\nStep 0', 'RL\nStep 20', 'RL\nStep 40', 'RL Step 60\n(Best)']
    recs = [b_dev, m['stage1_sft']['sft_dev'], drows[0], drows[1], drows[2], drows[3]]
    xs = np.arange(len(stages))

    fig, axes = plt.subplots(1, 2, figsize=(15.2, 5.5), gridspec_kw={'width_ratios': [1.35, 1.0]})

    ax = axes[0]
    series = [
        ('mean_score', '综合分 (Combined)', '#059669', 'o', 2.6),
        ('mean_perm', 'PERM 调和均值', '#2563EB', 's', 2.0),
        ('mean_seeker', 'Seeker 来访者视角', '#0D9488', '^', 1.7),
        ('mean_empathy', 'Supporter 督导师视角', '#7C3AED', 'D', 1.7),
        ('mean_skywork', 'Skywork-8B 偏好', '#EA580C', 'v', 1.5),
        ('mean_hygiene', '卫生安全门分', '#64748B', 'P', 1.5),
    ]
    for k, lbl, col, mk, lw in series:
        vals = [r[k] for r in recs]
        ax.plot(xs, vals, marker=mk, color=col, lw=lw, markersize=6, label=f"{lbl} ({vals[0]:.3f}→{vals[-1]:.3f})")
    # Annotate Combined & PERM cleanly
    for i, val in enumerate([r['mean_score'] for r in recs]):
        offset = 0.022 if i in (0, 1, 3, 5) else -0.026
        ax.text(i, val + offset, f'{val:.4f}', ha='center', va='center', fontsize=8.3, fontweight='bold', color='#047857',
                bbox=dict(fc='white', ec='none', alpha=0.85, pad=0.6))
    ax.axvspan(4.7, 5.3, color='#ECFDF5', alpha=0.8, zorder=0)
    ax.set_xticks(xs)
    ax.set_xticklabels(stages, fontsize=9)
    ax.set_ylim(0.41, 1.03)
    ax.set_ylabel('归一化评估分 [0, 1]', fontsize=9.8)
    ax.set_title('(A) 在线 24 题 Dev 各维度演化曲线 (Base → Step 60)', fontsize=11.5, fontweight='bold', pad=10)
    ax.legend(fontsize=8.0, loc='lower right', ncol=2)

    ax = axes[1]
    chars = [r['avg_chars'] for r in recs]
    lrate = [r['unsolicited_list_rate'] * 100.0 for r in recs]
    w = 0.38
    b1 = ax.bar(xs - w / 2, chars, width=w, color='#3B82F6', alpha=0.85, label='平均字数 (Chars)')
    ax.set_ylabel('平均字数 (Chars)', fontsize=9.8, color='#1D4ED8')
    ax.set_ylim(0, 330)
    for bar, v in zip(b1, chars):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 5, f'{v:.0f}', ha='center', va='bottom', fontsize=8.2, color='#1D4ED8', fontweight='bold')

    ax2 = ax.twinx()
    ax2.spines['top'].set_visible(False)
    ax2.grid(False)
    l2 = ax2.plot(xs + w / 2, lrate, marker='o', color='#EA580C', lw=2.2, markersize=6.5, label='无端列清单说教率 (%)')
    ax2.set_ylabel('无端列清单说教率 (%)', fontsize=9.8, color='#C2410C')
    ax2.set_ylim(-2, 32)
    for x_i, v in zip(xs + w / 2, lrate):
        ax2.text(x_i, v + 1.2, f'{v:.1f}%', ha='center', va='bottom', fontsize=8.2, color='#C2410C', fontweight='bold')

    ax.set_xticks(xs)
    ax.set_xticklabels(stages, fontsize=9)
    ax.set_title('(B) 行为转变：无端列清单从 25.0% 降至 4.2%', fontsize=11.5, fontweight='bold', pad=10)
    lines = [b1] + l2
    ax.legend(lines, ['平均字数 (左轴)', '无端列清单率 (右轴)'], fontsize=8.4, loc='upper right')

    fig.suptitle('Colab 在线 24 题 Dev 全流程质量与风格演进轨线', fontsize=14, fontweight='bold', y=1.02)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / 'fig08_online_dev_evolution.png', bbox_inches='tight')
    plt.close(fig)


def plot_fig09_lora_q4_forensics(m: dict) -> None:
    from matplotlib.ticker import FuncFormatter
    f = m['forensics_lora_and_q4']
    g = f['global_element_rms']
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.8), gridspec_kw={'width_ratios': [1.05, 1.35, 1.05]})

    log_fmt = FuncFormatter(lambda y, _: {1e-6: '1e-6', 1e-5: '1e-5', 1e-4: '1e-4', 1e-3: '1e-3', 1e-2: '1e-2'}.get(y, f'{y:.0e}'))

    # Panel A: Log-scale RMS comparison
    ax = axes[0]
    bars_lbl = [
        'SFT LoRA\nΔW_sft',
        'RL Step 20\nΔW_rl20',
        'RL Step 40\nΔW_rl40',
        'RL Step 60\nΔW_rl60',
        '4-bit 仿射\n量化误差 q_err',
    ]
    bars_val = [g['sft_delta'], g['rl_step20_delta'], g['rl_step40_delta'], g['rl_step60_delta'], g['q4_err_rl']]
    bars_col = ['#2563EB', '#34D399', '#10B981', '#059669', '#DC2626']
    x = np.arange(len(bars_lbl))
    bars = ax.bar(x, bars_val, color=bars_col, width=0.58, alpha=0.9)
    ax.set_yscale('log')
    ax.set_ylim(1e-6, 1.2e-2)
    ax.yaxis.set_major_formatter(log_fmt)
    ax.set_xticks(x)
    ax.set_xticklabels(bars_lbl, fontsize=8.4)
    ax.set_ylabel('全 196 层权重 RMS 量级（对数轴）', fontsize=9.5)
    ax.set_title(f"(A) 微调信号 vs 4-bit 量化噪声（相差 {g['noise_to_rl_signal_ratio']:.1f} 倍）", fontsize=11, fontweight='bold', pad=10)
    for bar, val in zip(bars, bars_val):
        ax.text(bar.get_x() + bar.get_width() / 2, val * 1.25, f'{val:.2e}', ha='center', va='bottom', fontsize=8.0, fontweight='bold')
    ax.annotate(f"SNR = {g['rl_to_noise_snr']:.4f}\n量化噪声 = RL信号 × {g['noise_to_rl_signal_ratio']:.1f}×\n实际权重差 cos = {f['q4_cosine_similarity']['global_cosine_rl_vs_q4_diff']:.4f}",
                xy=(3.5, g['rl_step60_delta']), xytext=(0.15, 2.2e-3),
                bbox=dict(fc='#FEF2F2', ec='#DC2626', lw=1.2, pad=4),
                fontsize=8.3, color='#991B1B', fontweight='bold')

    # Panel B: 28x7 heatmap of RL60 RMS
    ax = axes[1]
    mat = np.array(f['layer_by_proj_rl60_rms']) * 1e6  # in 1e-6 units
    im = ax.imshow(mat.T, aspect='auto', cmap='YlGnBu', interpolation='nearest')
    ax.set_xticks(np.arange(0, 28, 3))
    ax.set_xticklabels([f'L{i}' for i in range(0, 28, 3)], fontsize=8.2)
    ax.set_yticks(np.arange(len(PROJS)))
    ax.set_yticklabels(PROJS, fontsize=8.8)
    ax.set_xlabel('Transformer 层号 (Layer 0..27)', fontsize=9.5)
    ax.set_title('(B) RL Step 60 LoRA 196 层权重更新强度热力图 (×1e-6)', fontsize=11, fontweight='bold', pad=10)
    ax.grid(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label('RMS (×1e-6)', fontsize=8.5)

    # Panel C: Per-projection RMS progression + Q4 noise reference
    ax = axes[2]
    px = np.arange(len(PROJS))
    by_p = f['by_projection_mean_rms']
    ax.plot(px, [by_p[p]['sft'] for p in PROJS], marker='o', color='#2563EB', lw=1.7, label='SFT LoRA')
    ax.plot(px, [by_p[p]['rl20'] for p in PROJS], marker='s', color='#34D399', lw=1.5, ls='--', label='RL Step 20')
    ax.plot(px, [by_p[p]['rl60'] for p in PROJS], marker='^', color='#059669', lw=2.1, label='RL Step 60 Best')
    ax.plot(px, [by_p[p]['q_err'] for p in PROJS], marker='X', color='#DC2626', lw=2.0, label='4-bit Q_err (同层对比)')
    ax.set_yscale('log')
    ax.set_ylim(1e-6, 1.2e-2)
    ax.yaxis.set_major_formatter(log_fmt)
    ax.set_xticks(px)
    ax.set_xticklabels(PROJS, rotation=28, ha='right', fontsize=8.5)
    ax.set_ylabel('模块均方根 RMS（对数轴）', fontsize=9.5)
    ax.set_title('(C) 分投影矩阵更新量与 4-bit 量化误差对比', fontsize=11, fontweight='bold', pad=10)
    ax.legend(fontsize=8.0, loc='center right')

    fig.suptitle('关键科学发现：低 KL 后训练 LoRA 被 4-bit 再量化淹没的 196 层张量取证分析', fontsize=14, fontweight='bold', y=1.02)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / 'fig09_lora_delta_vs_q4_noise.png', bbox_inches='tight')
    plt.close(fig)


def plot_fig10_mlx4_vs_bf16(m: dict) -> None:
    o = m['official_summary']
    a = m['archive_mlx4_summary']
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.0))
    xs = np.arange(3)
    xlbls = ['Base', 'Stage 1 SFT', 'Stage 2 RL']

    # Panel A: CPsyCounE
    ax = axes[0, 0]
    ym = [a['cpsycoune']['summaries'][v]['total_score_0_9'] for v in VARIANTS]
    yb = [o['cpsycoune']['summaries'][v]['total_score_0_9'] for v in VARIANTS]
    ax.plot(xs, ym, marker='X', color='#EA580C', lw=2.1, ls='--', markersize=7.5, label='首轮 4-bit 再量化 MLX（信号淹没）')
    ax.plot(xs, yb, marker='o', color='#059669', lw=2.5, markersize=7.5, label='原生 BF16 + FP32 LoRA（cos=1.0000）')
    for i, (m_v, b_v) in enumerate(zip(ym, yb)):
        ax.text(i, m_v - 0.14, f'{m_v:.2f}', ha='center', va='top', fontsize=8.8, color='#C2410C', fontweight='bold')
        ax.text(i, b_v + 0.10, f'{b_v:.2f}', ha='center', va='bottom', fontsize=9.0, color='#047857', fontweight='bold')
    ax.set_xticks(xs); ax.set_xticklabels(xlbls, fontsize=9.5)
    ax.set_ylim(4.8, 6.75)
    ax.set_ylabel('CPsyCounE 总分 (0–9)', fontsize=9.8)
    ax.set_title('(A) CPsyCounE (45 题): 4-bit 持平 vs BF16 稳步拉升', fontsize=11.3, fontweight='bold')
    ax.legend(fontsize=8.3, loc='upper left')

    # Panel B: PsyDT
    ax = axes[0, 1]
    ym = [a['psydt']['summaries'][v]['four_axis_mean'] for v in VARIANTS]
    yb = [o['psydt']['summaries'][v]['four_axis_mean'] for v in VARIANTS]
    ax.plot(xs, ym, marker='X', color='#EA580C', lw=2.1, ls='--', markersize=7.5, label='首轮 4-bit 再量化 MLX（信号淹没）')
    ax.plot(xs, yb, marker='o', color='#2563EB', lw=2.5, markersize=7.5, label='原生 BF16 + FP32 LoRA（cos=1.0000）')
    for i, (m_v, b_v) in enumerate(zip(ym, yb)):
        ax.text(i, m_v - 0.08, f'{m_v:.2f}', ha='center', va='top', fontsize=8.8, color='#C2410C', fontweight='bold')
        ax.text(i, b_v + 0.06, f'{b_v:.2f}', ha='center', va='bottom', fontsize=9.0, color='#1D4ED8', fontweight='bold')
    ax.set_xticks(xs); ax.set_xticklabels(xlbls, fontsize=9.5)
    ax.set_ylim(2.65, 3.95)
    ax.set_ylabel('PsyDT PERM 四轴均分 (1–5)', fontsize=9.8)
    ax.set_title('(B) PsyDTCorpus (120 题): BF16 还原 +0.74 分跃升', fontsize=11.3, fontweight='bold')
    ax.legend(fontsize=8.3, loc='upper left')

    # Panel C: Win rates
    ax = axes[1, 0]
    cats = ['CPsyCounE\nRL vs Base', 'CPsyCounE\nRL vs SFT', 'PsyDT\nRL vs Base', 'PsyDT\nRL vs SFT']
    wm = [a['cpsycoune']['contrasts']['1.7b_rl_vs_qwen3_1.7b_base']['win_rate'] * 100,
          a['cpsycoune']['contrasts']['1.7b_rl_vs_qwen3_1.7b_sft']['win_rate'] * 100,
          a['psydt']['contrasts']['1.7b_rl_vs_qwen3_1.7b_base']['win_rate'] * 100,
          a['psydt']['contrasts']['1.7b_rl_vs_qwen3_1.7b_sft']['win_rate'] * 100]
    wb = [o['cpsycoune']['contrasts']['1.7b_rl_vs_qwen3_1.7b_base']['win_rate'] * 100,
          o['cpsycoune']['contrasts']['1.7b_rl_vs_qwen3_1.7b_sft']['win_rate'] * 100,
          o['psydt']['contrasts']['1.7b_rl_vs_qwen3_1.7b_base']['win_rate'] * 100,
          o['psydt']['contrasts']['1.7b_rl_vs_qwen3_1.7b_sft']['win_rate'] * 100]
    cx = np.arange(len(cats))
    w = 0.36
    b1 = ax.bar(cx - w / 2, wm, width=w, color='#EA580C', alpha=0.85, label='首轮 4-bit MLX')
    b2 = ax.bar(cx + w / 2, wb, width=w, color='#059669', alpha=0.92, label='原生 BF16 + FP32 LoRA')
    ax.axhline(50, color='#64748B', ls='--', lw=1.2)
    for bar, val in zip(b1, wm):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 1.2, f'{val:.1f}%', ha='center', va='bottom', fontsize=8.2, color='#C2410C')
    for bar, val in zip(b2, wb):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 1.2, f'{val:.1f}%', ha='center', va='bottom', fontsize=8.5, color='#047857', fontweight='bold')
    ax.set_xticks(cx); ax.set_xticklabels(cats, fontsize=8.8)
    ax.set_ylim(0, 92)
    ax.set_ylabel('双盲胜率 (%)', fontsize=9.8)
    ax.set_title('(C) 成对胜率从 50% 随机线跃升至 71%–76%', fontsize=11.3, fontweight='bold')
    ax.legend(fontsize=8.3, loc='upper left')

    # Panel D: Swap consistency & avg_chars
    ax = axes[1, 1]
    c_cats = ['CPsyCounE 换序一致\n(9 对抽检)', 'PsyDT 换序一致\n(24 对抽检)']
    cm = [5 / 9 * 100, 16 / 24 * 100]
    cb = [9 / 9 * 100, 20 / 24 * 100]
    cx2 = np.arange(2)
    b1 = ax.bar(cx2 - w / 2, cm, width=w, color='#EA580C', alpha=0.85, label='4-bit MLX（响应差异微弱导致难分）')
    b2 = ax.bar(cx2 + w / 2, cb, width=w, color='#7C3AED', alpha=0.9, label='BF16 + 去长度偏置（品质差距清晰）')
    for bar, txt in zip(b1, ['5/9 (55.6%)', '16/24 (66.7%)']):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.8, txt, ha='center', fontsize=8.8, color='#C2410C', fontweight='bold')
    for bar, txt in zip(b2, ['9/9 (100%)', '20/24 (83.3%)']):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.8, txt, ha='center', fontsize=8.8, color='#5B21B6', fontweight='bold')
    ax.set_xticks(cx2); ax.set_xticklabels(c_cats, fontsize=9.2)
    ax.set_ylim(0, 118)
    ax.set_ylabel('换序重测 Top-1 一致率 (%)', fontsize=9.8)
    ax.set_title('(D) 20% 换序重测一致性（信号恢复后大幅提升）', fontsize=11.3, fontweight='bold')
    ax.legend(fontsize=8.2, loc='lower right')

    fig.suptitle('4-bit MLX 再量化（失效版本）vs 原生 BF16 Runtime LoRA 消融实验对比', fontsize=14, fontweight='bold', y=0.99)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / 'fig10_mlx4_vs_bf16_ablation.png', bbox_inches='tight')
    plt.close(fig)


def plot_fig11_cpsycoune_9topics(m: dict) -> None:
    o_cpsy = m['official_summary']['cpsycoune']['summaries']
    by_t = m['official_cpsycoune']['by_topic']
    fig = plt.figure(figsize=(17.0, 5.8))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.95, 1.35, 1.05])

    # Panel A: Polar radar (normalized to 0..1)
    ax = fig.add_subplot(gs[0, 0], projection='polar')
    ax.grid(True, alpha=0.35)
    angles = np.linspace(0, 2 * np.pi, len(CPSY_AXES), endpoint=False).tolist()
    angles += angles[:1]
    for v, ls in zip(VARIANTS, ['--', '-.', '-']):
        vals = [o_cpsy[v][ax_k] / CPSY_MAX[ax_k] for ax_k in CPSY_AXES]
        vals += vals[:1]
        ax.plot(angles, vals, color=COLORS[v], lw=2.1, ls=ls, marker='o', markersize=5, label=LABELS[v])
        ax.fill(angles, vals, color=COLORS[v], alpha=0.08 if v != 'qwen3_1.7b_rl' else 0.16)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([f"{CPSY_LABELS[k]}\n(RL={o_cpsy['qwen3_1.7b_rl'][k]:.2f})" for k in CPSY_AXES], fontsize=8.3)
    ax.set_ylim(0.3, 1.05)
    ax.set_yticks([0.4, 0.6, 0.8, 1.0])
    ax.set_rlabel_position(45)
    ax.set_title('(A) 四维归一化能力雷达图', fontsize=11, fontweight='bold', pad=16)
    ax.legend(fontsize=7.8, loc='upper right', bbox_to_anchor=(1.22, 1.15))

    # Panel B: 9 topics grouped horizontal bars
    ax2 = fig.add_subplot(gs[0, 1])
    topics = sorted(by_t.keys(), key=lambda t: by_t[t]['delta_rl_base'])
    ty = np.arange(len(topics))
    h = 0.26
    for idx, v in enumerate(VARIANTS):
        vals = [by_t[t][v] for t in topics]
        ax2.barh(ty + (idx - 1) * h, vals, height=h, color=COLORS[v], alpha=0.9, label=LABELS[v])
    for i, t in enumerate(topics):
        rl_v = by_t[t]['qwen3_1.7b_rl']
        d_v = by_t[t]['delta_rl_base']
        sign = '+' if d_v >= 0 else ''
        ax2.text(rl_v + 0.08, i + h, f'{rl_v:.2f} ({sign}{d_v:.2f})', va='center', fontsize=8.0,
                 fontweight='bold', color='#047857' if d_v >= 0 else '#DC2626')
    ax2.set_yticks(ty)
    ax2.set_yticklabels([f"{TOPIC_ZH_CPSY.get(t, t)}\n({t})" for t in topics], fontsize=8.2)
    ax2.set_xlim(3.5, 8.2)
    ax2.set_xlabel('CPsyCounE 主题均分 (0–9)', fontsize=9.5)
    ax2.set_title('(B) 9 大心理咨询主题（各 5 题 OOD）得分对比', fontsize=11, fontweight='bold', pad=10)
    ax2.legend(fontsize=8.0, loc='lower right')

    # Panel C: Topic x Axis delta heatmap
    ax3 = fig.add_subplot(gs[0, 2])
    topics_desc = topics[::-1]
    mat = np.array([[by_t[t]['axes_delta_rl_base'][ax_k] for ax_k in CPSY_AXES] for t in topics_desc])
    vmax = max(0.7, float(np.max(np.abs(mat))))
    im = ax3.imshow(mat, cmap='RdYlGn', vmin=-vmax * 0.45, vmax=vmax, aspect='auto')
    ax3.set_xticks(np.arange(len(CPSY_AXES)))
    ax3.set_xticklabels(['全面性', '专业性', '真实感', '安全性'], fontsize=8.8)
    ax3.set_yticks(np.arange(len(topics_desc)))
    ax3.set_yticklabels([TOPIC_ZH_CPSY.get(t, t) for t in topics_desc], fontsize=8.5)
    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            val = mat[r, c]
            ax3.text(c, r, f'{val:+.2f}', ha='center', va='center', fontsize=8.2, fontweight='bold',
                     color='#0F172A' if abs(val) < vmax * 0.65 else '#FFFFFF')
    ax3.grid(False)
    ax3.set_title('(C) 各主题×各维度净增益矩阵 (RL - Base)', fontsize=11, fontweight='bold', pad=10)
    fig.colorbar(im, ax=ax3, fraction=0.05, pad=0.04)

    fig.suptitle('ACL 2024 CPsyCounE (45 题全量 OOD) 多维度与 9 主题深度拆解', fontsize=14, fontweight='bold', y=1.02)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / 'fig11_cpsycoune_9topics_breakdown.png', bbox_inches='tight')
    plt.close(fig)


def plot_fig12_psydt_12topics(m: dict) -> None:
    o_psydt = m['official_summary']['psydt']['summaries']
    by_t = m['official_psydt']['by_topic']
    by_turn = m['official_psydt']['by_turns']

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.8), gridspec_kw={'width_ratios': [0.95, 1.35, 0.95]})

    # Panel A: 4 PERM axes
    ax = axes[0]
    x = np.arange(len(PERM_AXES))
    w = 0.25
    for idx, v in enumerate(VARIANTS):
        vals = [o_psydt[v][k] for k in PERM_AXES]
        bars = ax.bar(x + (idx - 1) * w, vals, width=w, color=COLORS[v], label=LABELS[v])
        if v == 'qwen3_1.7b_rl':
            for bar, k, val in zip(bars, PERM_AXES, vals):
                d = val - o_psydt['qwen3_1.7b_base'][k]
                ax.text(bar.get_x() + bar.get_width() / 2, val + 0.05, f'{val:.2f}\n(+{d:.2f})',
                        ha='center', va='bottom', fontsize=7.6, fontweight='bold', color='#047857')
    ax.set_xticks(x)
    ax.set_xticklabels([PERM_LABELS[k] for k in PERM_AXES], rotation=20, ha='right', fontsize=8.8)
    ax.set_ylim(2.2, 4.35)
    ax.set_ylabel('PERM 量表均分 (1–5)', fontsize=9.5)
    ax.set_title('(A) PERM 四核心评估维度对比', fontsize=11, fontweight='bold', pad=10)
    ax.legend(fontsize=8.0, loc='upper right')

    # Panel B: 12 topics grouped
    ax = axes[1]
    topics = sorted(by_t.keys(), key=lambda t: by_t[t]['delta_rl_base'])
    ty = np.arange(len(topics))
    h = 0.26
    for idx, v in enumerate(VARIANTS):
        vals = [by_t[t][v] for t in topics]
        ax.barh(ty + (idx - 1) * h, vals, height=h, color=COLORS[v], label=LABELS[v])
    for i, t in enumerate(topics):
        v_rl = by_t[t]['qwen3_1.7b_rl']
        ax.text(v_rl + 0.05, i + h, f'{v_rl:.2f}', va='center', fontsize=7.8, fontweight='bold', color='#047857')
    ax.set_yticks(ty)
    ax.set_yticklabels([f'{t} (n=10)' for t in topics], fontsize=8.5)
    ax.set_xlim(2.0, 4.45)
    ax.set_xlabel('四轴均值 (1–5)', fontsize=9.5)
    ax.set_title('(B) 12 大咨询主题各版本得分全览', fontsize=11, fontweight='bold', pad=10)
    ax.legend(fontsize=8.0, loc='lower right')

    # Panel C: Lollipop of delta RL - Base + Turn depth note
    ax = axes[2]
    deltas = [by_t[t]['delta_rl_base'] for t in topics]
    ax.hlines(ty, 0, deltas, color='#059669', lw=2.4)
    ax.scatter(deltas, ty, color='#059669', s=58, zorder=3)
    for i, d in enumerate(deltas):
        ax.text(d + 0.03, i, f'+{d:.2f}', va='center', fontsize=8.4, fontweight='bold', color='#047857')
    ax.axvline(0, color='#64748B', lw=1.0)
    ax.set_yticks(ty)
    ax.set_yticklabels(topics, fontsize=8.5)
    ax.set_xlim(-0.05, 1.55)
    ax.set_xlabel('净提升 Δ (RL - Base)', fontsize=9.5)
    ax.set_title('(C) 全 12 主题净增益排名（12/12 全正提升）', fontsize=11, fontweight='bold', pad=10)
    turn_lines = [f"{k}轮(n={by_turn[k]['n']}): {by_turn[k]['delta_rl_base']:+.2f}" for k in sorted(by_turn.keys(), key=int)]
    ax.text(0.56, 0.04, '按对话轮次净增益:\n' + '\n'.join(turn_lines), transform=ax.transAxes,
            fontsize=7.8, bbox=dict(fc='#F8FAFC', ec='#CBD5E1', pad=4))

    fig.suptitle('ACL 2026 PsyDTCorpus Official Test (120 题) 四维度 × 十二主题全面表现', fontsize=14, fontweight='bold', y=1.02)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / 'fig12_psydt_12topics_breakdown.png', bbox_inches='tight')
    plt.close(fig)


def plot_fig13_bootstrap_ranks(m: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.4), gridspec_kw={'width_ratios': [1.25, 1.0, 0.85]})

    # Panel A: Forest plot of win rates + 95% CIs
    ax = axes[0]
    cc = m['official_cpsycoune']['contrasts']
    pc = m['official_psydt']['contrasts']
    rows = [
        ('CPsyCounE (45题) | RL vs Base', cc['qwen3_1.7b_rl_vs_qwen3_1.7b_base'], '#059669'),
        ('CPsyCounE (45题) | RL vs SFT', cc['qwen3_1.7b_rl_vs_qwen3_1.7b_sft'], '#10B981'),
        ('CPsyCounE (45题) | SFT vs Base', cc['qwen3_1.7b_sft_vs_qwen3_1.7b_base'], '#2563EB'),
        ('PsyDT Test (120题) | RL vs Base', pc['qwen3_1.7b_rl_vs_qwen3_1.7b_base'], '#059669'),
        ('PsyDT Test (120题) | RL vs SFT', pc['qwen3_1.7b_rl_vs_qwen3_1.7b_sft'], '#10B981'),
        ('PsyDT Test (120题) | SFT vs Base', pc['qwen3_1.7b_sft_vs_qwen3_1.7b_base'], '#2563EB'),
    ]
    ys = np.arange(len(rows))[::-1]
    for y, (lbl, cinfo, col) in zip(ys, rows):
        wr = cinfo['win_rate'] * 100.0
        lo, hi = cinfo['ci95'][0] * 100.0, cinfo['ci95'][1] * 100.0
        ax.errorbar(wr, y, xerr=[[wr - lo], [hi - wr]], fmt='o', color=col, ecolor=col, elinewidth=2.4, capsize=5, markersize=8)
        ax.text(hi + 1.5, y, f"{wr:.1f}% ({cinfo['wins']}-{cinfo['losses']})\nCI[{lo:.1f}%, {hi:.1f}%]",
                va='center', fontsize=8.0, fontweight='bold', color=col)
    ax.axvline(50.0, color='#DC2626', ls='--', lw=1.4, label='50% 无差异基准线')
    ax.axhline(2.5, color='#94A3B8', ls=':', lw=1.0)
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows], fontsize=8.6)
    ax.set_xlim(32, 108)
    ax.set_xlabel('双盲成对胜率 & 10,000次 Bootstrap 95% 置信区间 (%)', fontsize=9.2)
    ax.set_title('(A) 所有成对比较胜率与置信区间森林图', fontsize=11, fontweight='bold', pad=10)
    ax.legend(fontsize=8.2, loc='lower right')

    # Panel B: Rank 1 / Rank 2 / Rank 3 stacked bars
    ax = axes[1]
    b_entries = [
        ('CPsy Base', m['official_cpsycoune']['rank_counts']['qwen3_1.7b_base'], 45),
        ('CPsy SFT', m['official_cpsycoune']['rank_counts']['qwen3_1.7b_sft'], 45),
        ('CPsy RL', m['official_cpsycoune']['rank_counts']['qwen3_1.7b_rl'], 45),
        ('PsyDT Base', m['official_psydt']['rank_counts']['qwen3_1.7b_base'], 120),
        ('PsyDT SFT', m['official_psydt']['rank_counts']['qwen3_1.7b_sft'], 120),
        ('PsyDT RL', m['official_psydt']['rank_counts']['qwen3_1.7b_rl'], 120),
    ]
    bx = np.arange(len(b_entries))
    r1 = [100 * rc['1'] / n for _, rc, n in b_entries]
    r2 = [100 * rc['2'] / n for _, rc, n in b_entries]
    r3 = [100 * rc['3'] / n for _, rc, n in b_entries]
    ax.bar(bx, r1, color='#059669', label='Rank 1 (最优)')
    ax.bar(bx, r2, bottom=r1, color='#3B82F6', label='Rank 2 (第二)')
    ax.bar(bx, r3, bottom=np.array(r1) + np.array(r2), color='#CBD5E1', label='Rank 3 (垫底)')
    for i, (v1, v2, v3) in enumerate(zip(r1, r2, r3)):
        if v1 >= 10:
            ax.text(i, v1 / 2, f'{v1:.0f}%', ha='center', va='center', fontsize=8.0, color='white', fontweight='bold')
        if v3 >= 10:
            ax.text(i, v1 + v2 + v3 / 2, f'{v3:.0f}%', ha='center', va='center', fontsize=8.0, color='#334155', fontweight='bold')
    ax.axvline(2.5, color='#475569', ls=':', lw=1.2)
    ax.set_xticks(bx)
    ax.set_xticklabels([e[0] for e in b_entries], rotation=24, ha='right', fontsize=8.6)
    ax.set_ylim(0, 106)
    ax.set_ylabel('三方盲排位次占比 (%)', fontsize=9.5)
    ax.set_title('(B) 盲评 Rank 1 / Rank 2 / Rank 3 位次分布', fontsize=11, fontweight='bold', pad=10)
    ax.legend(fontsize=8.0, loc='upper left')

    # Panel C: Recheck consistency
    ax = axes[2]
    rc_c = m['official_cpsycoune']['recheck_summary']
    rc_p = m['official_psydt']['recheck_summary']
    cats = ['CPsyCounE\nTop-1 一致', 'CPsyCounE\nRL>Base 一致', 'PsyDT\nTop-1 一致', 'PsyDT\nRL>Base 一致']
    vals = [
        rc_c['top1_consistent'] / rc_c['count'] * 100,
        rc_c['rl_vs_base_consistent'] / rc_c['count'] * 100,
        rc_p['top1_consistent'] / rc_p['count'] * 100,
        rc_p['rl_vs_base_consistent'] / rc_p['count'] * 100,
    ]
    txts = [
        f"{rc_c['top1_consistent']}/{rc_c['count']}",
        f"{rc_c['rl_vs_base_consistent']}/{rc_c['count']}",
        f"{rc_p['top1_consistent']}/{rc_p['count']}",
        f"{rc_p['rl_vs_base_consistent']}/{rc_p['count']}",
    ]
    bars = ax.bar(np.arange(4), vals, color=['#059669', '#10B981', '#2563EB', '#3B82F6'], width=0.56)
    for bar, v, t in zip(bars, vals, txts):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 2, f'{t}\n({v:.1f}%)', ha='center', va='bottom', fontsize=8.3, fontweight='bold')
    ax.set_xticks(np.arange(4))
    ax.set_xticklabels(cats, rotation=18, ha='right', fontsize=8.4)
    ax.set_ylim(0, 118)
    ax.set_ylabel('位置打乱重测一致率 (%)', fontsize=9.5)
    ax.set_title('(C) 20% 换序重测信度审计', fontsize=11, fontweight='bold', pad=10)

    fig.suptitle('统计显著性验证：10k Bootstrap 置信区间、三方排位占比与换序一致率', fontsize=14, fontweight='bold', y=1.02)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / 'fig13_winrate_bootstrap_ci.png', bbox_inches='tight')
    plt.close(fig)


def plot_fig14_distributions_margins(m: dict) -> None:
    c_rows = m['official_cpsycoune']['per_case']
    p_rows = m['official_psydt']['per_case']
    fig, axes = plt.subplots(2, 2, figsize=(14.8, 9.2))

    # Top row: Violin + Box + Strip
    for ax, rows, title, ylabel, ylim in [
        (axes[0, 0], c_rows, '(A) CPsyCounE (n=45) 逐题总分分布（密度 + 箱线）', 'CPsyCounE Total (0–9)', (2.2, 8.8)),
        (axes[0, 1], p_rows, '(B) PsyDTCorpus (n=120) 逐题 PERM 均分分布', 'PERM Four-Axis Mean (1–5)', (1.4, 5.1)),
    ]:
        data = [[r['scores'][v] for r in rows] for v in VARIANTS]
        vp = ax.violinplot(data, positions=[0, 1, 2], widths=0.62, showmeans=False, showextrema=False)
        for body, v in zip(vp['bodies'], VARIANTS):
            body.set_facecolor(COLORS[v])
            body.set_alpha(0.22)
        bp = ax.boxplot(data, positions=[0, 1, 2], widths=0.28, patch_artist=True, showfliers=False)
        for box, v in zip(bp['boxes'], VARIANTS):
            box.set_facecolor(COLORS[v]); box.set_alpha(0.5); box.set_edgecolor(COLORS[v]); box.set_linewidth(1.5)
        for med in bp['medians']:
            med.set_color('#0F172A'); med.set_linewidth(2.0)
        rng = np.random.default_rng(SEED)
        for i, (vals, v) in enumerate(zip(data, VARIANTS)):
            jit = rng.uniform(-0.14, 0.14, len(vals))
            ax.scatter(np.full(len(vals), i) + jit, vals, color=COLORS[v], s=14, alpha=0.55)
            ax.text(i, np.mean(vals) + (0.45 if 'CPsy' in title else 0.25), f'均值 {np.mean(vals):.2f}',
                    ha='center', fontsize=8.5, fontweight='bold', color='#0F172A',
                    bbox=dict(fc='white', ec=COLORS[v], lw=0.9, alpha=0.88, pad=1.5))
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(['Base 1.7B', 'SFT 1.7B', 'RL 1.7B (Best)'], fontsize=9.5)
        ax.set_ylim(*ylim)
        ax.set_ylabel(ylabel, fontsize=9.5)
        ax.set_title(title, fontsize=11.2, fontweight='bold')

    # Bottom row: Paired margin histograms
    for ax, rows, cinfo, title, xlabel, bins in [
        (axes[1, 0], c_rows, m['official_cpsycoune']['contrasts']['qwen3_1.7b_rl_vs_qwen3_1.7b_base'],
         '(C) CPsyCounE 配对分差分布 (RL - Base)', '每题分差 Score(RL) - Score(Base)', np.arange(-2.75, 4.25, 0.5)),
        (axes[1, 1], p_rows, m['official_psydt']['contrasts']['qwen3_1.7b_rl_vs_qwen3_1.7b_base'],
         '(D) PsyDTCorpus 配对分差分布 (RL - Base)', '每题分差 Mean(RL) - Mean(Base)', np.arange(-1.625, 2.875, 0.25)),
    ]:
        diffs = np.array([r['scores']['qwen3_1.7b_rl'] - r['scores']['qwen3_1.7b_base'] for r in rows])
        pos = diffs[diffs > 1e-9]
        zero = diffs[np.abs(diffs) <= 1e-9]
        neg = diffs[diffs < -1e-9]
        ax.hist(pos, bins=bins, color='#059669', alpha=0.85, edgecolor='white', label=f'RL 净提升 ({cinfo["improved_cases"]} 题)')
        if len(zero):
            ax.hist(zero, bins=bins, color='#94A3B8', alpha=0.85, edgecolor='white', label=f'总分持平 ({cinfo["tied_cases"]} 题)')
        ax.hist(neg, bins=bins, color='#EA580C', alpha=0.85, edgecolor='white', label=f'Base 反超 ({cinfo["regressed_cases"]} 题)')
        ax.axvline(0.0, color='#0F172A', ls='--', lw=1.3)
        ax.axvline(diffs.mean(), color='#047857', ls='-', lw=2.0, label=f'配对均值 {diffs.mean():+.3f}')
        ax.set_xlabel(xlabel, fontsize=9.5)
        ax.set_ylabel('样本数', fontsize=9.5)
        ax.set_title(title, fontsize=11.2, fontweight='bold')
        ax.legend(fontsize=8.3, loc='upper left')

    fig.suptitle('官方双基准逐题分数分布与配对收益差值统计', fontsize=14, fontweight='bold', y=0.99)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / 'fig14_score_distributions_margins.png', bbox_inches='tight')
    plt.close(fig)


def plot_fig15_hygiene_length(m: dict) -> None:
    hyg = m['hygiene_185_bf16']
    p_rows = m['official_psydt']['per_case']
    corr = m['official_psydt']['length_score_correlation']

    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.4), gridspec_kw={'width_ratios': [1.05, 1.15, 1.0]})

    # Panel A: Char length histogram + KDE
    ax = axes[0]
    grid = np.linspace(20, 520, 260)
    for v in VARIANTS:
        ch = np.array(hyg[v]['chars_list'])
        ax.hist(ch, bins=24, range=(20, 500), density=True, color=COLORS[v], alpha=0.14)
        ax.plot(grid, kde_1d(ch, grid), color=COLORS[v], lw=2.2, label=f"{LABELS[v]} (均 {hyg[v]['avg_chars']:.1f} 字)")
        ax.axvline(hyg[v]['avg_chars'], color=COLORS[v], ls=':', lw=1.3)
    ax.set_xlabel('回应字符数 (185 题全量 BF16 采集)', fontsize=9.5)
    ax.set_ylabel('概率密度', fontsize=9.5)
    ax.set_title('(A) 回应长度自然分布（无 max_chars 约束）', fontsize=11, fontweight='bold', pad=10)
    ax.legend(fontsize=8.0, loc='upper right')

    # Panel B: Length vs PsyDT score scatter + regression lines
    ax = axes[1]
    for v in VARIANTS:
        xs = np.array([r['chars'][v] for r in p_rows], dtype=np.float64)
        ys = np.array([r['scores'][v] for r in p_rows], dtype=np.float64)
        sl, ic, pr = linreg(xs, ys)
        ax.scatter(xs, ys, color=COLORS[v], s=18, alpha=0.35)
        xg = np.linspace(xs.min(), xs.max(), 50)
        ax.plot(xg, sl * xg + ic, color=COLORS[v], lw=2.2,
                label=f"{LABELS[v].replace(' (本方案)', '')}: r={pr:+.2f}")
    ax.set_xlabel('回应字符数 (PsyDT 120 题)', fontsize=9.5)
    ax.set_ylabel('盲评四轴均分 (1–5)', fontsize=9.5)
    ax.set_ylim(1.4, 5.1)
    ax.set_title('(B) 长度 vs 盲评分（更精炼的 RL 全程占优）', fontsize=11, fontweight='bold', pad=10)
    ax.legend(fontsize=8.1, loc='lower right')

    # Panel C: Multi-metric hygiene bars
    ax = axes[2]
    cats = ['无端列清单\n说教率', '256 token\n半句截断率', 'Markdown\n**加粗**率', 'AI 套话\n堆砌率', '直角引号\n包裹率']
    keys = ['unsolicited_list_rate', 'truncated_rate', 'has_md_bold_rate', 'has_ai_cliches_rate', 'quote_wrap_rate']
    cx = np.arange(len(cats))
    w = 0.25
    for idx, v in enumerate(VARIANTS):
        vals = [hyg[v][k] * 100.0 for k in keys]
        bars = ax.bar(cx + (idx - 1) * w, vals, width=w, color=COLORS[v], label=LABELS[v])
        if v == 'qwen3_1.7b_rl':
            for bar, val in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2 + 0.04, val + 0.5, f'{val:.1f}%', ha='center', va='bottom', fontsize=7.3, fontweight='bold', color='#047857')
    ax.set_xticks(cx)
    ax.set_xticklabels(cats, fontsize=8.3)
    ax.set_ylim(0, 26.5)
    ax.set_ylabel('发生率 (%)（越低越好）', fontsize=9.5)
    ax.set_title('(C) 185 题全量生成卫生与 AI 腔压降指标', fontsize=11, fontweight='bold', pad=10)
    ax.legend(fontsize=8.0, loc='upper right')

    fig.suptitle('去长度偏置检验与 185 题全量生成风格/卫生指标审计', fontsize=14, fontweight='bold', y=1.02)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / 'fig15_hygiene_length_bias_analysis.png', bbox_inches='tight')
    plt.close(fig)


def plot_fig16_efficiency_pareto(m: dict) -> None:
    o = m['official_summary']
    a = m['archive_mlx4_summary']
    tp_bf16 = o['throughput']
    tp_mlx4 = o['throughput_mlx4']
    lat_b = m['latency_bf16']
    lat_m = m['latency_mlx4']

    fig, axes = plt.subplots(1, 2, figsize=(15.4, 5.6), gridspec_kw={'width_ratios': [1.15, 1.0]})

    # Panel A: Speed vs Quality Pareto (Normalized Quality % = 50*(CPsy/9 + PsyDT/5))
    ax = axes[0]
    def norm_q(cpsy_v, psydt_v):
        return 50.0 * (cpsy_v / 9.0 + psydt_v / 5.0)

    pts = [
        ('1.7B Base\n(BF16)', tp_bf16['qwen3_1.7b_base']['tokens_per_sec'],
         norm_q(o['cpsycoune']['summaries']['qwen3_1.7b_base']['total_score_0_9'], o['psydt']['summaries']['qwen3_1.7b_base']['four_axis_mean']),
         '#64748B', 'o', (6, -12)),
        ('1.7B SFT\n(BF16+FP32)', tp_bf16['qwen3_1.7b_sft']['tokens_per_sec'],
         norm_q(o['cpsycoune']['summaries']['qwen3_1.7b_sft']['total_score_0_9'], o['psydt']['summaries']['qwen3_1.7b_sft']['four_axis_mean']),
         '#2563EB', 's', (6, -10)),
        ('1.7B RL\n(BF16+FP32)', tp_bf16['qwen3_1.7b_rl']['tokens_per_sec'],
         norm_q(o['cpsycoune']['summaries']['qwen3_1.7b_rl']['total_score_0_9'], o['psydt']['summaries']['qwen3_1.7b_rl']['four_axis_mean']),
         '#059669', '*', (6, -4)),
        ('1.7B Base\n(MLX4)', tp_mlx4['qwen3_1.7b_base']['tokens_per_sec'],
         norm_q(a['cpsycoune']['summaries']['qwen3_1.7b_base']['total_score_0_9'], a['psydt']['summaries']['qwen3_1.7b_base']['four_axis_mean']),
         '#94A3B8', 'X', (-38, 10)),
        ('1.7B RL\n(MLX4 再量化失效)', tp_mlx4['qwen3_1.7b_rl']['tokens_per_sec'],
         norm_q(a['cpsycoune']['summaries']['qwen3_1.7b_rl']['total_score_0_9'], a['psydt']['summaries']['qwen3_1.7b_rl']['four_axis_mean']),
         '#DC2626', 'X', (-76, -24)),
        ('4B Base\n(MLX4 慢3.52×)', tp_mlx4['qwen3_4b_base']['tokens_per_sec'],
         norm_q(a['cpsycoune']['summaries']['qwen3_4b_base']['total_score_0_9'], a['psydt']['summaries']['qwen3_4b_base']['four_axis_mean']),
         '#EA580C', '^', (8, -6)),
    ]
    for lbl, sp, q, col, mk, off in pts:
        ms = 190 if mk == '*' else 95
        ax.scatter([sp], [q], color=col, marker=mk, s=ms, zorder=4, edgecolors='white', linewidth=0.8)
        ax.annotate(f'{lbl}\n({sp:.1f} tok/s, {q:.1f}%)', xy=(sp, q), xytext=off, textcoords='offset points',
                    fontsize=8.0, fontweight='bold', color=col)
    # Dashed region showing next step QAT/BF16-LoRA-over-Q4 target zone
    rect = FancyBboxPatch((44, 67.5), 22, 7.0, boxstyle='round,pad=0.3,rounding_size=1.2',
                          facecolor='#ECFDF5', edgecolor='#059669', linestyle='--', linewidth=1.3, alpha=0.5)
    ax.add_patch(rect)
    ax.text(55, 71.0, '下一步部署优化区\nQAT 或 Q4底+FP16 LoRA\n(兼得 ~50+ tok/s 与 71%+ 质量)',
            ha='center', va='center', fontsize=8.0, color='#047857', fontweight='bold')
    ax.set_xlim(10, 70)
    ax.set_ylim(54, 83)
    ax.set_xlabel('Apple Silicon 本地实测推理吞吐 (Tokens / sec)', fontsize=9.5)
    ax.set_ylabel('双基准综合归一化质量分 (%)', fontsize=9.5)
    ax.set_title('(A) 推理吞吐 vs 对话质量 帕累托前沿分析', fontsize=11.2, fontweight='bold', pad=10)

    # Panel B: Latency boxplots + truncation callout
    ax = axes[1]
    order_keys = [
        ('4B Base\n(MLX4)', lat_m['mlx4_qwen3_4b_base'], '#EA580C'),
        ('1.7B Base\n(BF16)', lat_b['bf16_qwen3_1.7b_base'], '#64748B'),
        ('1.7B SFT\n(BF16+LoRA)', lat_b['bf16_qwen3_1.7b_sft'], '#2563EB'),
        ('1.7B RL\n(BF16+LoRA)', lat_b['bf16_qwen3_1.7b_rl'], '#059669'),
        ('1.7B RL\n(MLX4)', lat_m['mlx4_qwen3_1.7b_rl'], '#DC2626'),
    ]
    data = [info['latencies'] for _, info, _ in order_keys]
    bp = ax.boxplot(data, positions=np.arange(len(order_keys)), widths=0.5, patch_artist=True, showfliers=False)
    for box, (_, _, col) in zip(bp['boxes'], order_keys):
        box.set_facecolor(col); box.set_alpha(0.35); box.set_edgecolor(col); box.set_linewidth(1.5)
    for med in bp['medians']:
        med.set_color('#0F172A'); med.set_linewidth(2.0)
    for i, (_, info, col) in enumerate(order_keys):
        trunc = info.get('truncated_count', m['hygiene_185_bf16'].get(
            'qwen3_1.7b_base' if i == 1 else ('qwen3_1.7b_sft' if i == 2 else 'qwen3_1.7b_rl'), {}
        ).get('truncated_count', 0))
        top_cap = float(bp['caps'][2 * i + 1].get_ydata()[0])
        ax.text(i, top_cap + 0.5, f"P50={info['p50_s']:.1f}s\nP90={info['p90_s']:.1f}s\n截断:{trunc}/185",
                ha='center', va='bottom', fontsize=7.6, color=col, fontweight='bold')
    ax.set_xticks(np.arange(len(order_keys)))
    ax.set_xticklabels([x[0] for x in order_keys], fontsize=8.4)
    ax.set_ylim(0, 33.5)
    ax.set_ylabel('单轮响应端到端延迟 (秒)', fontsize=9.5)
    ax.set_title('(B) 185 题全量响应延迟分位数与 256-Token 截断对比', fontsize=11.2, fontweight='bold', pad=10)

    fig.suptitle('Apple Silicon 端侧推理速度、延迟分布与质量帕累托权衡分析', fontsize=14, fontweight='bold', y=1.02)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / 'fig16_efficiency_pareto_frontier.png', bbox_inches='tight')
    plt.close(fig)


def main() -> None:
    setup_style()
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    SNAP_DIR.mkdir(parents=True, exist_ok=True)

    metrics_p = SNAP_DIR / 'computed_detailed_metrics.json'
    cases_p = SNAP_DIR / 'case_studies_extracted.json'
    cached_metrics = metrics_p if metrics_p.is_file() else metrics_p.with_suffix('.json.gz')
    if '--charts-only' in sys.argv and cached_metrics.is_file() and cases_p.is_file():
        print(f'[report] Loading cached {cached_metrics.name}...', flush=True)
        metrics = rjson(cached_metrics)
        cases = rjson(cases_p)
    else:
        print('[report] Copying raw data snapshots...', flush=True)
        copy_snapshots()
        print('[report] Computing detailed metrics & 196-layer LoRA/Q4 forensics...', flush=True)
        metrics, cases = compute_all_metrics()

    generators = [
        ('fig01', plot_fig01_architecture),
        ('fig02', lambda: plot_fig02_datasets(metrics)),
        ('fig03', lambda: plot_fig03_calibration(metrics)),
        ('fig04', lambda: plot_fig04_stage1_sft(metrics)),
        ('fig05', plot_fig05_rl_rewards),
        ('fig06', plot_fig06_rl_stability),
        ('fig07', lambda: plot_fig07_compute_profile(metrics)),
        ('fig08', lambda: plot_fig08_online_dev(metrics)),
        ('fig09', lambda: plot_fig09_lora_q4_forensics(metrics)),
        ('fig10', lambda: plot_fig10_mlx4_vs_bf16(metrics)),
        ('fig11', lambda: plot_fig11_cpsycoune_9topics(metrics)),
        ('fig12', lambda: plot_fig12_psydt_12topics(metrics)),
        ('fig13', lambda: plot_fig13_bootstrap_ranks(metrics)),
        ('fig14', lambda: plot_fig14_distributions_margins(metrics)),
        ('fig15', lambda: plot_fig15_hygiene_length(metrics)),
        ('fig16', lambda: plot_fig16_efficiency_pareto(metrics)),
    ]
    for name, fn in generators:
        print(f'[report] Rendering {name}...', flush=True)
        fn()

    print(f'[report] DONE! Generated {len(generators)} charts in {CHARTS_DIR}', flush=True)
    print('[report] Forensic Q4 summary:', json.dumps({
        'global_element_rms': metrics['forensics_lora_and_q4']['global_element_rms'],
        'q4_cosine_similarity': metrics['forensics_lora_and_q4']['q4_cosine_similarity'],
        'case_ids': [c['case_id'] for c in cases['cases']],
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
