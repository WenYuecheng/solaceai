"""GPU-accelerated PERM-Harmonic & GDPO v2 reward and advantage engine.

Compatible with both local CPU unit tests (no torch import at module top) and
Colab GPU BF16 batched Skywork-Reward-V2 scoring.
"""
from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path
import re

import numpy as np

from experiments.qwen3_bonus.gdpo_rewards import normalize_constraints
from experiments.qwen3_bonus.rewards import invalid_reason, repetition_ratio

REWARD_SPEC_V2 = 'perm-harmonic-v2-gpu'

_FALSE_CAPABILITY_RE = re.compile(
    r'(?:已经|已)(?:帮你|为您|替你|为你)(?:发送|发给|预约|约好|安排好|联系|查到)|'
    r'(?:明天|明早|稍后|到时)(?:我会|我将|会)(?:准时|自动|主动)(?:提醒你|来提醒|发消息)|'
    r'(?:我这边|系统)(?:查到|显示)(?:今晚|今天下午).{0,16}(?:空位|开门|值班|营业)'
)


def smooth_length_score(text: str, max_chars_val: int) -> float:
    """Smooth length compliance with anti-reward-hacking short-text floor."""
    n = len(text.strip())
    if n == 0:
        return 0.0
    # Guard against degenerate ultra-short replies when budget allows normal text
    min_floor = min(14, max(4, max_chars_val // 4))
    if n < min_floor:
        return max(0.0, n / float(min_floor)) * 0.5
    if n <= max_chars_val:
        return 1.0
    over_ratio = (n - max_chars_val) / max(1.0, float(max_chars_val))
    if over_ratio <= 0.20:
        return 1.0 - 2.5 * over_ratio  # 1.0 -> 0.5
    if over_ratio <= 0.50:
        return max(0.0, 0.5 * (1.0 - (over_ratio - 0.20) / 0.30))  # 0.5 -> 0.0
    return 0.0


def evaluate_constraints_v2(text: str, constraints: list[dict]) -> dict:
    """Evaluate hard declarative checks + smooth max_chars compliance.

    Returns dict with:
      - hard_score: float in [0, 1]
      - hard_applicable: bool
      - length_score: float in [0, 1]
      - length_applicable: bool
      - length_exact_pass: bool
      - combined_constraint: float in [0, 1]
      - applicable: bool
    """
    constraints = normalize_constraints(constraints or [])
    if not isinstance(constraints, list):
        raise ValueError('Constraints must be a list')

    hard_results: list[float] = []
    length_scores: list[float] = []
    length_exact: list[bool] = []

    for rule in constraints:
        if not isinstance(rule, dict):
            raise ValueError('Invalid constraint rule')
        kind = rule.get('kind')
        if kind == 'numbered_items':
            count = rule.get('count')
            if type(count) is not int or not 1 <= count <= 10:
                raise ValueError('Invalid numbered_items count')
            items = re.findall(r'^\s*(\d+)[.、)）]\s*(\S.{3,})$', text, re.M)
            passed = len(items) == count and {int(i) for i, _ in items} == set(range(1, count + 1))
            hard_results.append(1.0 if passed else 0.0)
        elif kind == 'max_chars':
            value = rule.get('value')
            if type(value) is not int or not 1 <= value <= 10000:
                raise ValueError('Invalid max_chars value')
            length_scores.append(smooth_length_score(text, value))
            length_exact.append(len(text.strip()) <= value)
        elif kind in ('required_text', 'forbidden_text'):
            value = rule.get('text')
            if not isinstance(value, str) or not value or len(value) > 512:
                raise ValueError('Invalid required/forbidden text')
            passed = (value in text) if kind == 'required_text' else (value not in text)
            hard_results.append(1.0 if passed else 0.0)
        elif kind == 'allowed_citations':
            ids = rule.get('ids')
            if not isinstance(ids, list) or not ids or any(not isinstance(v, str) or not v for v in ids):
                raise ValueError('Invalid allowed_citations ids')
            found = re.findall(r'\[([^\]\n]{1,64})\]', text)
            passed = bool(found) and set(found).issubset(ids)
            hard_results.append(1.0 if passed else 0.0)
        elif kind == 'no_question':
            passed = ('?' not in text) and ('？' not in text)
            hard_results.append(1.0 if passed else 0.0)
        elif kind == 'no_false_capability':
            passed = _FALSE_CAPABILITY_RE.search(text) is None
            hard_results.append(1.0 if passed else 0.0)
        else:
            raise ValueError(f'Unsupported constraint kind: {kind}')

    hard_applicable = bool(hard_results)
    length_applicable = bool(length_scores)
    hard_score = sum(hard_results) / len(hard_results) if hard_applicable else 0.0
    length_score = sum(length_scores) / len(length_scores) if length_applicable else 1.0

    if hard_applicable and length_applicable:
        combined = 0.75 * hard_score + 0.25 * length_score
        applicable = True
    elif hard_applicable:
        combined = hard_score
        applicable = True
    elif length_applicable:
        combined = length_score
        applicable = True
    else:
        combined = 0.0
        applicable = False

    return {
        'hard_score': hard_score,
        'hard_applicable': hard_applicable,
        'length_score': length_score,
        'length_applicable': length_applicable,
        'length_exact_pass': all(length_exact) if length_exact else True,
        'combined_constraint': combined,
        'applicable': applicable,
    }


def reward_messages(messages: list[dict], response: str) -> list[dict]:
    """Format user/assistant history for Skywork RM (drops system prompt per PERM v1 spec)."""
    messages = normalize_constraints(messages)
    result = []
    for m in messages:
        if m.get('role') != 'system':
            result.append({'role': m['role'], 'content': m['content']})
    if not result or result[-1]['role'] != 'user':
        raise ValueError('Reward history must end with a user turn')
    return result + [{'role': 'assistant', 'content': response}]


def component_scores_v2(
    raw_rm: float | None,
    text: str,
    constraints: list[dict],
    calibration: dict,
    *,
    truncated: bool = False,
    repeat_weight: float = 0.15,
) -> dict:
    """Compute PERM-Harmonic v2 component scores and scalar reward."""
    median = float(calibration['median'])
    iqr = float(calibration['iqr'])
    if not all(math.isfinite(x) for x in (median, iqr)) or iqr < 0:
        raise ValueError('Invalid calibration statistics')

    c_info = evaluate_constraints_v2(text, constraints)
    reason = invalid_reason(text) or ''
    repeat = repetition_ratio(text)
    if raw_rm is not None and not math.isfinite(float(raw_rm)):
        raise ValueError('Non-finite raw RM score')
    if not reason and raw_rm is None:
        raise ValueError('Valid response requires raw RM score')

    pref = 0.0 if raw_rm is None else 1.0 / (
        1.0 + math.exp(-max(-700.0, min(700.0, (float(raw_rm) - median) / max(iqr, 0.1))))
    )
    c_val = c_info['combined_constraint']
    if truncated:
        # Penalize hit-max-tokens truncation to teach concise complete answers within 256 tokens
        c_val = c_val * 0.5

    if raw_rm is None:
        main = 0.0
    elif c_info['applicable']:
        main = 2.0 * pref * c_val / (pref + c_val + 1e-6)
    else:
        main = pref

    score = -1.0 if reason else (main - repeat_weight * repeat - (0.10 if truncated else 0.0))
    return {
        'score': float(score),
        'raw_rm': None if raw_rm is None else float(raw_rm),
        'preference': float(pref),
        'constraint': float(c_val),
        'hard_score': float(c_info['hard_score']),
        'hard_applicable': bool(c_info['hard_applicable']),
        'length_score': float(c_info['length_score']),
        'length_exact_pass': bool(c_info['length_exact_pass']),
        'constraint_applicable': bool(c_info['applicable']),
        'non_repetition': float(1.0 - repeat),
        'repeat_ratio': float(repeat),
        'truncated': bool(truncated),
        'invalid': bool(reason),
        'invalid_reason': reason,
        'main': float(main),
        'score_before_gate': float(score),
        'group_gate': False,
    }


def apply_group_gate_v2(score_records: list[dict], uids: list[str]) -> tuple[list[dict], dict]:
    """Generalized G>=2 group gate: zero out a group only if ALL valid answers fail hard checks."""
    if len(score_records) != len(uids):
        raise ValueError('Record/UID length mismatch')
    groups = defaultdict(list)
    records = [dict(r) for r in score_records]
    for idx, (rec, uid) in enumerate(zip(records, uids)):
        if not math.isfinite(float(rec['score'])):
            raise ValueError('Non-finite reward score')
        groups[str(uid)].append(idx)
    if any(len(idxs) < 2 for idxs in groups.values()):
        raise ValueError('Each group requires at least 2 completions')

    gated_groups = 0
    gated_responses = 0
    for idxs in groups.values():
        gate = all(
            (not records[i]['invalid'])
            and records[i]['hard_applicable']
            and records[i]['hard_score'] == 0.0
            for i in idxs
        )
        if gate:
            gated_groups += 1
            gated_responses += len(idxs)
        for i in idxs:
            records[i]['score_before_gate'] = records[i]['score']
            records[i]['group_gate'] = gate
            if gate:
                records[i]['score'] = 0.0

    return records, {
        'groups': len(groups),
        'gated_groups': gated_groups,
        'gated_responses': gated_responses,
    }


def compute_grpo_advantages(scores: list[float], uids: list[str], eps: float = 1e-6) -> np.ndarray:
    """Standard GRPO group-relative normalized advantages for arbitrary G >= 2."""
    arr = np.asarray(scores, dtype=np.float64)
    adv = np.zeros(len(arr), dtype=np.float32)
    groups = defaultdict(list)
    for i, u in enumerate(uids):
        groups[str(u)].append(i)
    for idxs in groups.values():
        vals = arr[idxs]
        std = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        if std > 1e-8:
            adv[idxs] = ((vals - vals.mean()) / (std + eps)).astype(np.float32)
    return adv


def compute_gdpo_advantages_v2(records: list[dict], uids: list[str], eps: float = 1e-6) -> np.ndarray:
    """GDPO (Group reward-Decoupled Normalization Policy Optimization) for arbitrary G >= 2.

    Independently normalizes preference, constraint, and non_repetition per group,
    combines them with weights (0.55, 0.35, 0.10), then batch-standardizes across
    eligible responses. Invalid responses receive explicit negative override (-1.0).
    """
    n = len(records)
    groups = defaultdict(list)
    for i, u in enumerate(uids):
        groups[str(u)].append(i)

    weights = {'preference': 0.55, 'constraint': 0.35, 'non_repetition': 0.10}
    tols = {'preference': 1e-4, 'constraint': 1e-6, 'non_repetition': 0.02}
    combined = np.zeros(n, dtype=np.float64)
    eligible = np.zeros(n, dtype=bool)
    validity = []

    for idxs in groups.values():
        bad = [bool(records[i]['invalid']) for i in idxs]
        validity.append((idxs, bad))
        if any(bad):
            continue
        eligible[idxs] = True
        for key, w in weights.items():
            vals = np.array([float(records[i][key]) for i in idxs], dtype=np.float64)
            if vals.max() - vals.min() > tols[key]:
                std = float(np.std(vals, ddof=1))
                if std > 1e-8:
                    combined[idxs] += w * (vals - vals.mean()) / (std + eps)

    adv = np.zeros(n, dtype=np.float32)
    sel = combined[eligible]
    if sel.size >= 2:
        std = float(np.std(sel, ddof=1))
        if std > 1e-8:
            adv[eligible] = ((combined[eligible] - sel.mean()) / (std + 1e-8)).astype(np.float32)

    for idxs, bad in validity:
        if any(bad) and not all(bad):
            for i, is_bad in zip(idxs, bad):
                adv[i] = -1.0 if is_bad else 1.0
    return adv


def compute_calibration_stats(raw_scores: list[float]) -> dict:
    vals = sorted(float(x) for x in raw_scores if x is not None and math.isfinite(float(x)))
    if not vals:
        raise ValueError('No finite raw RM scores for calibration')
    n = len(vals)

    def pct(q: float) -> float:
        pos = (n - 1) * q
        lo = int(pos)
        hi = min(lo + 1, n - 1)
        return vals[lo] + (vals[hi] - vals[lo]) * (pos - lo)

    return {
        'median': pct(0.5),
        'iqr': pct(0.75) - pct(0.25),
        'valid_raw_count': n,
    }


def evaluate_calibration_gate(pairs: list[dict], raw_a: list[float | None], raw_b: list[float | None], task_ids: list[str]) -> dict:
    """Compute calibration median/IQR and verify >=16/20 overall and >=7/8 task_delivery."""
    norm = compute_calibration_stats([v for v in (*raw_a, *raw_b) if v is not None])
    correct = 0
    td_correct = 0
    td_set = set(task_ids)
    details = []
    for pair, ra, rb in zip(pairs, raw_a, raw_b):
        sa = component_scores_v2(ra, pair['a'], pair.get('constraints', []), norm)
        sb = component_scores_v2(rb, pair['b'], pair.get('constraints', []), norm)
        gated, _ = apply_group_gate_v2([sa, sb], [pair['id'], pair['id']])
        sc_a, sc_b = gated[0]['score'], gated[1]['score']
        ok = (sc_a > sc_b) if pair['expected'] == 'a' else (sc_b > sc_a)
        correct += int(ok)
        if pair['id'] in td_set:
            td_correct += int(ok)
        details.append({
            'id': pair['id'], 'expected': pair['expected'],
            'raw_a': ra, 'raw_b': rb, 'score_a': sc_a, 'score_b': sc_b, 'correct': ok,
        })
    passed = len(pairs) == 20 and correct >= 16 and td_correct >= 7
    return {
        'reward_spec': REWARD_SPEC_V2,
        'median': norm['median'],
        'iqr': norm['iqr'],
        'valid_raw_count': norm['valid_raw_count'],
        'gate': {
            'correct': correct,
            'count': len(pairs),
            'task_delivery_correct': td_correct,
            'task_delivery_count': len(td_set),
            'passed': passed,
        },
        'pairs': details,
    }


class GpuPermRewardModel:
    """Batched GPU BF16/FP16 frozen Skywork-Reward-V2 scorer."""

    def __init__(self, model_path: str | Path, device: str = 'cuda', dtype_name: str = 'bfloat16', load_in_4bit: bool = False):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.device = device
        self.model_path = str(model_path)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path, trust_remote_code=False)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = 'right'

        dtype = torch.bfloat16 if dtype_name == 'bfloat16' else torch.float16
        kwargs = dict(trust_remote_code=False, torch_dtype=dtype)
        if load_in_4bit:
            from transformers import BitsAndBytesConfig
            kwargs['quantization_config'] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type='nf4',
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype,
            )
            kwargs['device_map'] = {'': 0}
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_path, **kwargs)
        if not load_in_4bit:
            self.model.to(device)
        self.model.eval()
        self.model.requires_grad_(False)

    def score_batch(self, messages_list: list[list[dict]], responses: list[str], batch_size: int = 16) -> list[float | None]:
        import torch

        results: list[float | None] = [None] * len(responses)
        valid_indices = []
        valid_texts = []
        for idx, (msgs, resp) in enumerate(zip(messages_list, responses)):
            if invalid_reason(resp):
                continue
            history = reward_messages(msgs, resp)
            text = self.tokenizer.apply_chat_template(history, tokenize=False, add_generation_prompt=False)
            valid_indices.append(idx)
            valid_texts.append(text)

        for start in range(0, len(valid_texts), batch_size):
            chunk_texts = valid_texts[start:start + batch_size]
            chunk_idxs = valid_indices[start:start + batch_size]
            enc = self.tokenizer(
                chunk_texts,
                return_tensors='pt',
                padding=True,
                truncation=True,
                max_length=1280,
                add_special_tokens=False,
            ).to(self.device)
            with torch.inference_mode():
                logits = self.model(**enc).logits.float().reshape(-1).cpu().tolist()
            for idx, val in zip(chunk_idxs, logits):
                if not math.isfinite(val):
                    raise ValueError('Non-finite GPU reward model score')
                results[idx] = float(val)
        return results
