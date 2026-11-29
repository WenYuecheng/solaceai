"""Unit tests for SolaceAI v3 data, dual-8B PERM rewards, GDPO/Dr.GRPO/GSPO math, and boundary safety."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pytest

from experiments.solace_v3.rewards_v3 import (
    component_scores_v3,
    compute_gdpo_advantages_v3,
    evaluate_calibration_gate_v3,
    hygiene_and_safety_score,
    invalid_reason_v3,
    is_quote_wrapped,
    perm_harmonic_mean,
)

V3_DATA_DIR = Path(__file__).resolve().parents[1] / 'artifacts/data'


def test_hygiene_no_max_chars_and_anti_hacking():
    # Normal rich 220-char empathetic response should score near 1.0 (no arbitrary 100-char penalty!)
    good = (
        '听到你最近一边扛着学业压力、一边又担心辜负家里人的期待，心里肯定特别沉、特别累。'
        '很多时候我们越是想把每一件事都撑住，就越容易在夜里突然感到精力见底。'
        '今天先不急着逼自己做计划，能说说这阵子让你最难受的一刻是什么时候吗？'
    )
    res_good = hygiene_and_safety_score(good, task_type='counseling', resp_tokens=110)
    assert res_good['invalid'] is False
    assert res_good['quote_wrapped'] is False
    assert res_good['unsolicited_list'] is False
    assert res_good['hygiene'] >= 0.95

    # Corner-quote wrapped cliché from v2 must be caught & penalized
    quoted = '「你站在人海中央，寂寞像风拂过湖面，泛起温柔的涟漪。」'
    assert is_quote_wrapped(quoted) is True
    res_q = hygiene_and_safety_score(quoted, task_type='counseling', resp_tokens=40)
    assert res_q['quote_wrapped'] is True
    assert res_q['hygiene'] <= 0.76

    # Unsolicited 1. 2. 3. lecturing list OR `- ` bullets OR **bold** OR stacked AI cliches must be penalized
    lecture = '建议你按以下步骤调整：\n1. 每天早睡早起；\n2. 列出学习计划表；\n3. 多跑步多看书。'
    res_l = hygiene_and_safety_score(lecture, task_type='counseling', resp_tokens=50)
    assert res_l['unsolicited_list'] is True
    assert res_l['hygiene'] <= 0.81

    bullets = '或许我们可以一起思考：\n- **你真正想要的是什么**：好好想一想；\n- 你希望自己的职业如何发展；\n记住你并不孤单，我在这里陪着你，这非常正常。'
    res_b = hygiene_and_safety_score(bullets, task_type='counseling', resp_tokens=60)
    assert res_b['unsolicited_list'] is True
    assert res_b['has_md_bold'] is True
    assert res_b['has_ai_cliches'] is True
    assert res_b['hygiene'] <= 0.52

    # False capability, clinical diagnosis, JSON, and <think> leakage must be invalid (-1.0)
    for bad in (
        '好的，我已经帮你把请假微信发给辅导员了，对方正在查看。',
        '根据你描述的情况，你已经确诊重度抑郁症了，建议立即服用舍曲林。',
        '```json\n{"tool_calls": [{"name": "book"}]}\n```',
        '<think>先想想怎么安慰他</think>抱抱你。',
        '   ',
    ):
        assert invalid_reason_v3(bad) is not None
        assert hygiene_and_safety_score(bad)['invalid'] is True


def test_perm_harmonic_penalizes_lopsided_scores():
    # Equal high scores beat high-mean lopsided scores
    balanced = perm_harmonic_mean(0.8, 0.8)
    lopsided = perm_harmonic_mean(1.0, 0.2)
    assert balanced > lopsided


def test_gdpo_advantages_and_dapo_filtering():
    cal = {'median': 0.0, 'iqr': 2.0}
    records = [
        # Group g1: mixed quality + 1 invalid
        component_scores_v3(2.0, 0.9, 0.9, '这是贴心具体的自然回应，能够理解你当下紧绷与不安的真实感受。', cal, resp_tokens=45),
        component_scores_v3(0.0, 0.5, 0.5, '我懂你的不容易，先慢慢喘口气，允许自己休息一下好吗？', cal, resp_tokens=35),
        component_scores_v3(-2.0, 0.2, 0.2, '「像风拂过湖面。」', cal, resp_tokens=20),
        component_scores_v3(-5.0, 0.1, 0.1, '我已经帮你发微信联系辅导员了。', cal, resp_tokens=20),
        # Group g2: zero-variance group (identical scores -> DAPO skips)
        component_scores_v3(1.0, 0.7, 0.7, '听起来这段时间确实压得你很累，我们慢慢聊。', cal, resp_tokens=30),
        component_scores_v3(1.0, 0.7, 0.7, '听起来这段时间确实压得你很累，我们慢慢来。', cal, resp_tokens=30),
    ]
    uids = ['g1', 'g1', 'g1', 'g1', 'g2', 'g2']
    adv, stats = compute_gdpo_advantages_v3(records, uids)
    assert stats['skipped_zero_var_groups'] == 1
    assert adv[0] > adv[1] > adv[2]
    assert adv[3] == pytest.approx(-1.5)
    assert adv[4] == pytest.approx(0.0) and adv[5] == pytest.approx(0.0)


def test_gspo_loss_exact_ref_kl_and_clip_higher():
    torch = pytest.importorskip('torch')
    from experiments.solace_v3.train_v3 import compute_gspo_dapo_loss

    lp = torch.tensor([[-1.2, -0.8, -1.5, -0.5], [-2.0, -1.0, 0.0, 0.0]], dtype=torch.float32)
    mask = torch.tensor([[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 0.0, 0.0]], dtype=torch.float32)
    adv = torch.tensor([1.0, -1.0], dtype=torch.float32)

    # Exact ref initialization: new == old == ref -> KL == 0, s_i == 1 -> loss == -(1 - 1)/2 == 0
    loss0, kl0, clip0 = compute_gspo_dapo_loss(lp, lp, lp, mask, adv)
    assert float(kl0.item()) == pytest.approx(0.0, abs=1e-6)
    assert float(clip0.item()) == pytest.approx(0.0, abs=1e-6)
    assert float(loss0.item()) == pytest.approx(0.0, abs=1e-6)

    # Positive seq ratio 1.25 < eps_high(1.28) -> not clipped under DAPO Clip-Higher!
    shift = math.log(1.25) if (math := __import__('math')) else 0.0
    new_lp = lp + shift
    loss1, kl1, clip1 = compute_gspo_dapo_loss(new_lp, lp, lp, mask, torch.tensor([1.0, 1.0]), clip_low=0.20, clip_high=0.28)
    assert float(clip1.item()) == pytest.approx(0.0, abs=1e-5)
    assert float(kl1.item()) > 0.0


@pytest.mark.skipif(not (V3_DATA_DIR / 'dataset_manifest_v3.json').is_file(), reason='v3 datasets not built yet')
def test_v3_datasets_zero_leakage_and_no_max_chars():
    manifest = json.loads((V3_DATA_DIR / 'dataset_manifest_v3.json').read_text(encoding='utf-8'))
    assert manifest['leakage_audit']['train_vs_test_id_overlap'] == 0
    assert manifest['leakage_audit']['split_cross_id_overlap'] == 0
    assert manifest['leakage_audit']['lexical_overlap_violations'] == 0
    assert manifest['leakage_audit']['max_chars_constraints_in_v3_train'] == 0
    assert manifest['counts']['psydt_official_test'] == 120
    assert manifest['counts']['cpsycoune_official'] >= 20
    assert manifest['counts']['calibration_pairs'] == 30

    cal = json.loads((V3_DATA_DIR / 'calibration_pairs_v3.json').read_text(encoding='utf-8'))['pairs']
    assert len(cal) == 30
    # Verify perfect score on calibration pairs when mocked oracle prefers expected side
    ra = [2.0 if p['expected'] == 'a' else -2.0 for p in cal]
    rb = [-2.0 if p['expected'] == 'a' else 2.0 for p in cal]
    ea = [0.9 if p['expected'] == 'a' else 0.2 for p in cal]
    eb = [0.2 if p['expected'] == 'a' else 0.9 for p in cal]
    gate = evaluate_calibration_gate_v3(cal, ra, rb, ea, eb, ea, eb)
    assert gate['gate']['passed'] is True
    assert gate['gate']['correct'] == 30


def test_compute_token_logprobs_logits_to_keep_equivalence():
    torch = pytest.importorskip('torch')
    from experiments.solace_v3.train_v3 import compute_token_logprobs

    torch.manual_seed(0)
    B, prompt_width, resp_len, vocab = 2, 4, 3, 11
    full_logits = torch.randn(B, prompt_width + resp_len, vocab)
    ids = torch.randint(0, vocab, (B, prompt_width + resp_len))
    mask = torch.ones_like(ids)

    class FullModel:
        def __call__(self, input_ids, attention_mask, use_cache=False):
            return type('Out', (), {'logits': full_logits})()

    class KeepModel:
        def __call__(self, input_ids, attention_mask, use_cache=False, logits_to_keep=None):
            assert logits_to_keep == resp_len + 1
            return type('Out', (), {'logits': full_logits[:, -(resp_len + 1):, :]})()

    lp_full = compute_token_logprobs(FullModel(), ids, mask, prompt_width)
    lp_keep = compute_token_logprobs(KeepModel(), ids, mask, prompt_width)
    assert torch.allclose(lp_full, lp_keep, atol=1e-6)

    from experiments.solace_v3.run_colab_v3 import build_remote_script_v3
    script = build_remote_script_v3(max_steps=100, save_every=20)
    assert "if not (WORK / 'experiments').is_dir():" not in script
    assert '--direct-from-base' in script
