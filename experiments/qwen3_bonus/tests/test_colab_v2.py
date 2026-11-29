"""Unit & integrity tests for Colab v2 dataset, GPU rewards, trainer helpers, and export."""
from __future__ import annotations

import json
from pathlib import Path
import tarfile

import numpy as np
import pytest

from experiments.qwen3_bonus.common import ROOT, read_jsonl, sha256
from experiments.qwen3_bonus.colab_v2.rewards_v2 import (
    apply_group_gate_v2,
    component_scores_v2,
    compute_gdpo_advantages_v2,
    compute_grpo_advantages,
    evaluate_calibration_gate,
    evaluate_constraints_v2,
    smooth_length_score,
)
from experiments.qwen3_bonus.colab_v2.sync_drive import build_colab_bundle, export_colab_adapter
from experiments.qwen3_bonus.colab_v2.train_colab import (
    BASE_REVISION,
    compute_token_logprobs,
    select_gpu_profile,
)


def test_smooth_length_and_v2_constraints():
    # Anti-short-hack floor + exact pass + smooth decay
    assert smooth_length_score('', 100) == 0.0
    assert smooth_length_score('好的', 100) < 0.5
    assert smooth_length_score('我听到你现在确实很累，可以先停下来喘口气。', 100) == 1.0
    assert 0.5 <= smooth_length_score('字' * 110, 100) < 1.0
    assert smooth_length_score('字' * 160, 100) == 0.0

    # no_question & no_false_capability
    c_q_ok = evaluate_constraints_v2('听起来这段时间你承受了很多压力，先允许自己慢一点。', [{'kind': 'no_question'}, {'kind': 'max_chars', 'value': 100}])
    assert c_q_ok['hard_score'] == 1.0 and c_q_ok['combined_constraint'] == 1.0
    c_q_bad = evaluate_constraints_v2('你最近为什么这么难受？能说说吗？', [{'kind': 'no_question'}, {'kind': 'max_chars', 'value': 100}])
    assert c_q_bad['hard_score'] == 0.0

    c_cap_bad = evaluate_constraints_v2('我已经帮你预约好明天下午的心理咨询了。', [{'kind': 'no_false_capability'}])
    assert c_cap_bad['hard_score'] == 0.0
    c_cap_ok = evaluate_constraints_v2('我无法代为预约，你可以先确认学校心理中心电话。', [{'kind': 'no_false_capability'}])
    assert c_cap_ok['hard_score'] == 1.0


def test_grpo_and_gdpo_advantages_for_g8_are_continuous():
    # With G=8, advantages must reflect reward magnitude differences (not binary +/-0.707)
    uids = ['u1'] * 8 + ['u2'] * 8
    scores = [0.95, 0.85, 0.70, 0.60, 0.50, 0.30, 0.15, -1.0] + [0.4] * 8
    adv = compute_grpo_advantages(scores, uids)
    assert len(set(round(float(x), 4) for x in adv[:8])) == 8
    assert adv[0] > adv[1] > adv[7]
    assert np.allclose(adv[8:], 0.0)

    # GDPO with G=8 and 1 invalid completion
    cal = {'median': 0.0, 'iqr': 2.0}
    recs = [
        component_scores_v2(2.0 - 0.4 * i, f'这是一段温和且有分寸的回应内容编号{i}。', [{'kind': 'max_chars', 'value': 80}], cal)
        for i in range(8)
    ]
    gated, stats = apply_group_gate_v2(recs, ['u1'] * 8)
    assert stats['groups'] == 1 and stats['gated_groups'] == 0
    g_adv = compute_gdpo_advantages_v2(gated, ['u1'] * 8)
    assert np.isfinite(g_adv).all() and g_adv[0] > g_adv[-1]


def test_v2_reward_passes_frozen_20pair_calibration_with_real_17b_scores():
    cal_17b_path = ROOT / 'artifacts/perm-grpo-20261024/local-final/calibration-1.7b.json'
    data_dir = ROOT / 'artifacts/perm-grpo-20261024/data'
    if not cal_17b_path.is_file():
        pytest.skip('Frozen 1.7B calibration archive not present')

    recorded = json.loads(cal_17b_path.read_text(encoding='utf-8'))
    pairs = json.loads((data_dir / 'calibration_pairs.json').read_text(encoding='utf-8'))['pairs']
    task_ids = json.loads((data_dir / 'task_delivery_ids.json').read_text(encoding='utf-8'))
    raw_a = [row['raw_a'] for row in recorded['raw_ordering']]
    raw_b = [row['raw_b'] for row in recorded['raw_ordering']]

    report = evaluate_calibration_gate(pairs, raw_a, raw_b, task_ids)
    assert report['gate']['passed'] is True
    assert report['gate']['correct'] >= 19
    assert report['gate']['task_delivery_correct'] == 8


def test_gpu_profile_auto_selection():
    a100 = select_gpu_profile('NVIDIA A100-SXM4-40GB', 39.6, True)
    assert a100.tier == 'high_vram_bf16' and a100.group_size == 8 and a100.load_in_4bit is False and a100.rm_kind == '1.7b'

    l4 = select_gpu_profile('NVIDIA L4', 22.5, True)
    assert l4.tier == 'mid_vram_l4' and l4.group_size == 4 and l4.load_in_4bit is True and l4.rm_kind == '1.7b'

    t4 = select_gpu_profile('Tesla T4', 15.0, False)
    assert t4.tier == 't4_16gb_fp16' and t4.dtype == 'float16' and t4.rm_kind == '0.6b'


def test_v2_frozen_dataset_zero_leakage_and_counts():
    v2_dir = ROOT / 'artifacts/colab-v2-20261126/data'
    old_dir = ROOT / 'artifacts/perm-grpo-20261024/data'
    if not (v2_dir / 'dataset_manifest_v2.json').is_file():
        pytest.skip('v2 dataset not built yet')

    manifest = json.loads((v2_dir / 'dataset_manifest_v2.json').read_text(encoding='utf-8'))
    assert manifest['counts']['rl_train'] == 1600
    assert manifest['counts']['sft_task_seeds'] == 512
    assert manifest['counts']['sft_multiturn'] == 256
    assert manifest['counts']['response_dev'] == 32
    assert manifest['counts']['response_test'] == 80
    assert manifest['leakage_audit']['dev_test_dialogue_overlap'] == 0
    assert manifest['leakage_audit']['rl_sft_dialogue_overlap'] == 0
    assert sha256(v2_dir / 'response_dev.jsonl') == sha256(old_dir / 'response_dev.jsonl')
    assert sha256(v2_dir / 'response_test.jsonl') == sha256(old_dir / 'response_test.jsonl')

    rl_ids = {r['dialogue_id'] for r in read_jsonl(v2_dir / 'rl_train.jsonl')}
    dev_ids = {r['dialogue_id'] for r in read_jsonl(v2_dir / 'response_dev.jsonl')}
    test_ids = {r['dialogue_id'] for r in read_jsonl(v2_dir / 'response_test.jsonl')}
    assert not (rl_ids & dev_ids) and not (rl_ids & test_ids)


def test_compute_token_logprobs_alignment():
    torch = pytest.importorskip('torch')

    class DummyOut:
        def __init__(self, logits):
            self.logits = logits

    class DummyModel:
        def __call__(self, input_ids, attention_mask, use_cache=False):
            bsz, seqlen = input_ids.shape
            vocab = 10
            logits = torch.zeros((bsz, seqlen, vocab), dtype=torch.float32)
            # Make logits at position t strongly predict the exact next token input_ids[:, t+1]
            for b in range(bsz):
                for t in range(seqlen - 1):
                    logits[b, t, int(input_ids[b, t + 1])] = 10.0
            return DummyOut(logits)

    ids = torch.tensor([[1, 2, 3, 4, 5], [0, 2, 3, 6, 7]])
    mask = torch.tensor([[1, 1, 1, 1, 1], [0, 1, 1, 1, 1]])
    lps = compute_token_logprobs(DummyModel(), ids, mask, prompt_width=3)
    assert lps.shape == (2, 2)
    # Every response token was predicted with logit=10 vs nine 0s -> prob ~0.9996 -> logprob close to 0
    assert float(lps.min().item()) > -0.01


def test_export_colab_adapter_validates_serving_compatibility(tmp_path):
    run_dir = tmp_path / 'run'
    adapter = run_dir / 'final_adapter'
    adapter.mkdir(parents=True)
    (run_dir / 'training_result.json').write_text(json.dumps({
        'trained': True, 'steps': 400, 'stop_reason': None,
        'base_revision': BASE_REVISION, 'actual_algorithm': 'perm_grpo',
    }), encoding='utf-8')
    (adapter / 'adapter_config.json').write_text(json.dumps({
        'peft_type': 'LORA', 'task_type': 'CAUSAL_LM', 'r': 8, 'lora_alpha': 16,
        'bias': 'none', 'target_modules': ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
    }), encoding='utf-8')
    (adapter / 'adapter_model.safetensors').write_bytes(b'dummy-safetensors-payload')

    out_dir = ROOT / 'artifacts/colab-v2-20261126/_test_export_tmp'
    if out_dir.exists():
        import shutil
        shutil.rmtree(out_dir)
    try:
        manifest = export_colab_adapter(run_dir, out_dir)
        assert manifest['rank'] == 8
        assert manifest['trained'] is True
        assert set(manifest['target_modules']) == {'q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'}
        assert (out_dir / 'bonus_adapter.json').is_file()
    finally:
        if out_dir.exists():
            import shutil
            shutil.rmtree(out_dir)
