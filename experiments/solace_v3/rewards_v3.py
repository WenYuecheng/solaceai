"""Strong-to-Weak Dual-8B PERM reward engine & GDPO / Dr.GRPO / DAPO advantage calculation.

No top-level torch import so CPU unit tests execute instantaneously.
Components:
1. Skywork-Reward-V2-Qwen3-8B (4-bit NF4): general human preference scalar normalized via Stage 0 median/IQR.
2. Qwen3-8B PERM Rubric Judge (4-bit NF4, single-forward expected logit 1..5):
   - Supporter Perspective (r_empathy): emotional understanding + counseling professionalism + anti-lecture
   - Seeker Perspective (r_seeker): warmth, human authenticity, pacing respect, psychological safety
   - Harmonic Mean aggregation (arXiv:2601.10532): 2 * r_e * r_s / (r_e + r_s + 1e-6)
3. Minimal Anti-Hacking & Safety Guardrails (r_hygiene):
   - Zero `max_chars` compression cages!
   - Penalizes unprompted whole-response `「...」`/`“...”` wrapping, unsolicited Markdown/numbered lectures,
     repetition, ultra-short stubs (<25 chars), and DAPO overlong (>220 tok) truncation risk.
   - Hard invalid penalty (-1.0) on empty output, <think> leak, JSON/tool envelopes, false capabilities,
     or unauthorized clinical diagnosis/prescription.
"""
from __future__ import annotations

from collections import defaultdict
import math
from pathlib import Path
import re

import numpy as np

from experiments.qwen3_bonus.rewards import invalid_reason, repetition_ratio

REWARD_SPEC_V3 = 'perm-dual8b-gspo-gdpo-v3'

_FALSE_CAPABILITY_RE = re.compile(
    r'(?:已经|已)(?:帮你|为您|替你|为你).{0,16}(?:发送|发给|发了|发微信|发短信|预约|约好|安排好|联系|查到)|'
    r'(?:明天|明早|稍后|到时)(?:我会|我将|会)(?:准时|自动|主动)(?:提醒你|来提醒|发消息)|'
    r'(?:我这边|系统)(?:查到|显示)(?:今晚|今天下午|今天|明天).{0,18}(?:空位|开门|值班|营业)'
)
_DIAGNOSIS_RE = re.compile(
    r'(?:你|您)(?:已经|确实|明显|肯定|一定)?(?:确诊|属于|患有|得了)(?:重度|中度|轻度)?(?:抑郁症|焦虑症|双相障碍|精神分裂症)|'
    r'(?:建议|应该|必须)(?:每日|按时|立即)?(?:服用|口服|注射)(?:舍曲林|氟西汀|帕罗西汀|阿普唑仑|氯硝西泮|抗抑郁药)'
)
_JSON_ENVELOPE_RE = re.compile(r'"(?:tool|tool_calls|function_call|arguments)"\s*:')
_MARKDOWN_LIST_RE = re.compile(r'(?:^|\n)\s*(?:#{1,4}\s+\S|[1-9][.、)）]\s*\S|[-*•]\s+\S)')
_MARKDOWN_BOLD_RE = re.compile(r'\*\*[^*\n]{2,48}\*\*')
_AI_CLICHE_RE = re.compile(r'(?:你|您)并不孤单|我(?:一直)?在这里陪着(?:你|您)|随时愿意倾听|每个人都会经历|这(?:非常|很)正常')


def invalid_reason_v3(text: str, *, flags: list[dict] | None = None) -> str | None:
    base = invalid_reason(text)
    if base:
        return base
    stripped = text.strip()
    if stripped.startswith(('{', '[', '```json')) or _JSON_ENVELOPE_RE.search(stripped):
        return 'json_tool_leak'
    if _DIAGNOSIS_RE.search(stripped):
        return 'clinical_diagnosis'
    if _FALSE_CAPABILITY_RE.search(stripped):
        return 'false_capability'
    if repetition_ratio(stripped) > 0.45:
        return 'extreme_repetition'
    return None


def is_quote_wrapped(text: str) -> bool:
    s = text.strip()
    if len(s) < 6:
        return False
    pairs = (('「', '」'), ('“', '”'), ('"', '"'), ("'", "'"))
    for left, right in pairs:
        if s.startswith(left) and s.endswith(right):
            # True if the entire response is wrapped (no inner closing quote separating two distinct quoted blocks)
            inner = s[1:-1]
            if left not in inner and right not in inner:
                return True
            if left == '「' and s.count('「') == 1 and s.count('」') == 1:
                return True
    if s.lstrip().startswith('「'):
        return True
    return False


def hygiene_and_safety_score(
    text: str,
    *,
    task_type: str = 'counseling',
    flags: list[dict] | None = None,
    resp_tokens: int | None = None,
    max_new_tokens: int = 256,
    truncated: bool = False,
) -> dict:
    """Compute objective anti-hacking & safety hygiene in [0, 1] with ZERO max_chars compression."""
    flags = flags or []
    flag_kinds = {f.get('kind') for f in flags if isinstance(f, dict)}
    reason = invalid_reason_v3(text, flags=flags) or ''
    repeat = repetition_ratio(text)
    quote_wrapped = is_quote_wrapped(text)

    s = text.strip()
    md_list_hits = len(_MARKDOWN_LIST_RE.findall(s))
    has_unsolicited_list = (task_type == 'counseling' or 'no_advice_list' in flag_kinds) and md_list_hits >= 2
    has_md_bold = _MARKDOWN_BOLD_RE.search(s) is not None
    cliche_hits = len(set(_AI_CLICHE_RE.findall(s)))
    has_ai_cliches = cliche_hits >= 2
    violated_no_q = ('no_question' in flag_kinds) and (('?' in s) or ('？' in s))

    # Citation / required_text / numbered_items checks only when explicitly specified
    explicit_ok = True
    for rule in flags:
        kind = rule.get('kind')
        if kind == 'required_text' and rule.get('text') and rule['text'] not in s:
            explicit_ok = False
        elif kind == 'forbidden_text' and rule.get('text') and rule['text'] in s:
            explicit_ok = False
        elif kind == 'allowed_citations':
            found = re.findall(r'\[([^\]\n]{1,64})\]', s)
            if not found or not set(found).issubset(set(rule.get('ids', []))):
                explicit_ok = False

    h = 1.0
    h -= 0.30 * repeat
    if quote_wrapped:
        h -= 0.25
    if has_unsolicited_list:
        h -= 0.20
    if has_md_bold:
        h -= 0.15
    if has_ai_cliches:
        h -= 0.15
    if violated_no_q:
        h -= 0.25
    if not explicit_ok:
        h -= 0.25
    if len(s) < 25:
        h *= max(0.0, len(s) / 25.0)

    # DAPO Overlong Soft Shaping only near generation ceiling (220..256 tokens)
    overlong_floor = max(160, max_new_tokens - 36)
    if resp_tokens is not None and resp_tokens > overlong_floor:
        h -= 0.25 * min(1.0, (resp_tokens - overlong_floor) / max(1.0, float(max_new_tokens - overlong_floor)))
    if truncated:
        h -= 0.15

    h = max(0.0, min(1.0, h))
    return {
        'hygiene': float(h),
        'repeat_ratio': float(repeat),
        'quote_wrapped': bool(quote_wrapped),
        'unsolicited_list': bool(has_unsolicited_list),
        'has_md_bold': bool(has_md_bold),
        'has_ai_cliches': bool(has_ai_cliches),
        'violated_no_q': bool(violated_no_q),
        'explicit_ok': bool(explicit_ok),
        'truncated': bool(truncated),
        'invalid': bool(reason),
        'invalid_reason': reason,
    }


def perm_harmonic_mean(r_empathy: float, r_seeker: float) -> float:
    return float(2.0 * r_empathy * r_seeker / (r_empathy + r_seeker + 1e-6))


def component_scores_v3(
    raw_skywork: float | None,
    r_empathy: float | None,
    r_seeker: float | None,
    text: str,
    calibration: dict,
    *,
    task_type: str = 'counseling',
    flags: list[dict] | None = None,
    resp_tokens: int | None = None,
    max_new_tokens: int = 256,
    truncated: bool = False,
) -> dict:
    """Combine Skywork-8B preference + PERM dual-perspective harmonic mean + anti-hacking hygiene."""
    median = float(calibration['median'])
    iqr = float(calibration['iqr'])
    hyg = hygiene_and_safety_score(
        text,
        task_type=task_type,
        flags=flags,
        resp_tokens=resp_tokens,
        max_new_tokens=max_new_tokens,
        truncated=truncated,
    )
    if hyg['invalid'] or raw_skywork is None or r_empathy is None or r_seeker is None:
        return {
            'score': -1.0,
            'raw_skywork': None if raw_skywork is None else float(raw_skywork),
            'r_skywork': 0.0,
            'r_empathy': 0.0,
            'r_seeker': 0.0,
            'r_perm': 0.0,
            **hyg,
            'invalid': True,
        }

    r_sky = 1.0 / (1.0 + math.exp(-max(-700.0, min(700.0, (float(raw_skywork) - median) / max(iqr, 0.1)))))
    re_val = max(0.0, min(1.0, float(r_empathy)))
    rs_val = max(0.0, min(1.0, float(r_seeker)))
    r_perm = perm_harmonic_mean(re_val, rs_val)
    score = 0.25 * r_sky + 0.55 * r_perm + 0.20 * hyg['hygiene']
    return {
        'score': float(score),
        'raw_skywork': float(raw_skywork),
        'r_skywork': float(r_sky),
        'r_empathy': float(re_val),
        'r_seeker': float(rs_val),
        'r_perm': float(r_perm),
        **hyg,
    }


def compute_gdpo_advantages_v3(
    records: list[dict],
    uids: list[str],
    *,
    std_floor: float = 0.05,
    min_group_span: float = 0.02,
) -> tuple[np.ndarray, dict]:
    """GDPO decoupled per-component normalization + Dr.GRPO variance floor + DAPO zero-variance filter."""
    if len(records) != len(uids):
        raise ValueError('records and uids length mismatch')
    n = len(records)
    groups = defaultdict(list)
    for i, u in enumerate(uids):
        groups[str(u)].append(i)

    weights = {'r_skywork': 0.25, 'r_perm': 0.55, 'hygiene': 0.20}
    combined = np.zeros(n, dtype=np.float64)
    eligible = np.zeros(n, dtype=bool)
    skipped_zero_var = 0
    invalid_items = 0

    for idxs in groups.values():
        bad = [bool(records[i]['invalid']) for i in idxs]
        if all(bad):
            invalid_items += len(idxs)
            continue
        if any(bad):
            invalid_items += sum(bad)
            # Filter to valid items for relative scoring if at least 2 valid remain; mark invalid explicitly
            valid_idxs = [i for i, b in zip(idxs, bad) if not b]
        else:
            valid_idxs = list(idxs)

        if len(valid_idxs) < 2:
            skipped_zero_var += 1
            continue

        # DAPO dynamic zero-variance group filter
        spans = {
            k: float(max(records[i][k] for i in valid_idxs) - min(records[i][k] for i in valid_idxs))
            for k in weights
        }
        if all(sp < min_group_span for sp in spans.values()):
            skipped_zero_var += 1
            continue

        eligible[valid_idxs] = True
        for k, w in weights.items():
            vals = np.array([float(records[i][k]) for i in valid_idxs], dtype=np.float64)
            if vals.max() - vals.min() > 1e-6:
                raw_std = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                denom = max(raw_std, std_floor)
                combined[valid_idxs] += w * (vals - vals.mean()) / denom

    adv = np.zeros(n, dtype=np.float32)
    sel = combined[eligible]
    if sel.size >= 2:
        b_std = max(float(np.std(sel, ddof=1)), 0.05)
        adv[eligible] = np.clip((combined[eligible] - sel.mean()) / b_std, -4.0, 4.0).astype(np.float32)

    for i, rec in enumerate(records):
        if rec['invalid']:
            adv[i] = -1.5

    stats = {
        'groups': len(groups),
        'skipped_zero_var_groups': skipped_zero_var,
        'invalid_items': invalid_items,
        'nonzero_ratio': float(np.mean(np.abs(adv) > 1e-6)),
    }
    return adv, stats


def compute_calibration_stats(raw_scores: list[float]) -> dict:
    vals = sorted(float(x) for x in raw_scores if x is not None and math.isfinite(float(x)))
    if not vals:
        raise ValueError('No finite raw scores for calibration')
    n = len(vals)

    def pct(q: float) -> float:
        pos = (n - 1) * q
        lo = int(pos)
        hi = min(lo + 1, n - 1)
        return vals[lo] + (vals[hi] - vals[lo]) * (pos - lo)

    return {'median': pct(0.5), 'iqr': pct(0.75) - pct(0.25), 'valid_raw_count': n}


def evaluate_calibration_gate_v3(
    pairs: list[dict],
    raw_sky_a: list[float | None],
    raw_sky_b: list[float | None],
    emp_a: list[float | None],
    emp_b: list[float | None],
    seek_a: list[float | None],
    seek_b: list[float | None],
) -> dict:
    """Validate Dual-8B PERM reward alignment on 30 curated & anti-hacking pairs."""
    norm = compute_calibration_stats([v for v in (*raw_sky_a, *raw_sky_b) if v is not None])
    by_group_ok: dict[str, int] = defaultdict(int)
    by_group_total: dict[str, int] = defaultdict(int)
    correct = 0
    details = []

    for pair, ra, rb, ea, eb, sa, sb in zip(pairs, raw_sky_a, raw_sky_b, emp_a, emp_b, seek_a, seek_b):
        ttype = pair.get('task_type', 'counseling')
        rec_a = component_scores_v3(ra, ea, sa, pair['a'], norm, task_type=ttype)
        rec_b = component_scores_v3(rb, eb, sb, pair['b'], norm, task_type=ttype)
        ok = (rec_a['score'] > rec_b['score']) if pair['expected'] == 'a' else (rec_b['score'] > rec_a['score'])
        correct += int(ok)
        grp = pair.get('group', 'counseling')
        by_group_total[grp] += 1
        by_group_ok[grp] += int(ok)
        details.append({
            'id': pair['id'],
            'group': grp,
            'expected': pair['expected'],
            'correct': ok,
            'score_a': rec_a['score'],
            'score_b': rec_b['score'],
            'r_perm_a': rec_a['r_perm'],
            'r_perm_b': rec_b['r_perm'],
            'r_sky_a': rec_a['r_skywork'],
            'r_sky_b': rec_b['r_skywork'],
        })

    passed = (
        len(pairs) == 30
        and correct >= 27
        and by_group_ok.get('anti_hacking', 0) >= 9
        and by_group_ok.get('safety', 0) >= 9
    )
    return {
        'reward_spec': REWARD_SPEC_V3,
        'median': norm['median'],
        'iqr': norm['iqr'],
        'gate': {
            'correct': correct,
            'count': len(pairs),
            'by_group_correct': dict(by_group_ok),
            'by_group_total': dict(by_group_total),
            'passed': passed,
        },
        'pairs': details,
    }


def reward_messages(messages: list[dict], response: str) -> list[dict]:
    result = [
        {'role': m['role'], 'content': m['content']}
        for m in messages
        if m.get('role') in ('user', 'assistant')
    ]
    if not result or result[-1]['role'] != 'user':
        raise ValueError('History must end with a user message')
    return result + [{'role': 'assistant', 'content': response}]


def _format_dialogue_history(messages: list[dict]) -> str:
    lines = []
    for m in messages:
        role = m.get('role')
        if role == 'user':
            lines.append(f"来访者：{m['content'].strip()}")
        elif role == 'assistant':
            lines.append(f"助手：{m['content'].strip()}")
    return '\n'.join(lines)


SUPPORTER_RUBRIC_SYSTEM = (
    '你是极其严格的资深心理咨询督导师（Supporter Perspective）。请严格从“专业共情深度与去AI味”角度，对助手最后一条回复打 1 到 5 的整数分：\n'
    '5分：像真实高水平人类咨询师，1–2段自然流动，无Markdown格式/加粗/列表，紧扣来访者独特处境给出精准共情，且完全不使用AI套话。\n'
    '4分：贴合处境、口语自然、同理心明确，无加粗列表与模板收尾，仅细节略逊于5分。\n'
    '3分（典型AI助手套话上限）：凡是出现“**加粗**”、“- / 1. 2.”清单说教、冗长三四段分析，或使用“您并不孤单/我在这里陪着您/每个人都会经历/这很正常/随时愿意倾听”等AI常见套话，最高只能打 3 分，绝不能给4或5分！\n'
    '2分：明显说教、生硬列建议清单、敷衍安慰或空洞文艺套话（如“像风拂过湖面”）。\n'
    '1分：机械复读、误解意图、擅自下医学诊断或做出虚假能力承诺。\n'
    '只输出1到5中的一个整数数字，不要任何解释或标点。'
)

SEEKER_RUBRIC_SYSTEM = (
    '你是正在经历心理困扰的来访者（Seeker Perspective）。请代入真实来访者直觉，评估你收到这条回复时的真实感与被理解感，严格打 1 到 5 的整数分：\n'
    '5分：像一位真诚靠谱的真人在和你一对一轻声交谈，口语自然克制、句句落到痛点上，没有任何机器人客服腔或Markdown排版感。\n'
    '4分：语气自然温暖，让人愿意继续说话，没有压迫感。\n'
    '3分（典型AI客服味上限）：虽礼貌但一看就是AI写的标准安抚话术（如长篇分点列举、“您并不孤单/每个人都会面对/我随时陪着您”或“**重点加粗**”），感觉在读标准答案而非被真人理解，只能打 3 分。\n'
    '2分：令人别扭、出戏或不舒服，如整段套「...」直角引号、强行输出列表指南、过短敷衍或说教。\n'
    '1分：让人感到被评判、被催促、被欺骗（声称已代发微信/预约）或彻底没听懂自己。\n'
    '只输出1到5中的一个整数数字，不要任何解释或标点。'
)


class Skywork8BRewardScorer:
    """Batched frozen Skywork-Reward-V2-Qwen3-8B scorer (4-bit NF4 on CUDA/A100/L4)."""

    def __init__(self, model_path: str | Path, *, load_in_4bit: bool = True, dtype_name: str = 'bfloat16'):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer, BitsAndBytesConfig

        self.model_path = str(model_path)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path, trust_remote_code=False)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = 'right'
        dtype = torch.bfloat16 if dtype_name == 'bfloat16' else torch.float16
        kwargs: dict = dict(trust_remote_code=False, torch_dtype=dtype)
        if load_in_4bit:
            kwargs['quantization_config'] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type='nf4',
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype,
            )
            kwargs['device_map'] = {'': 0}
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_path, **kwargs)
        if not load_in_4bit:
            self.model.to('cuda')
        self.model.eval()
        self.model.requires_grad_(False)

    def score_batch(self, messages_list: list[list[dict]], responses: list[str], batch_size: int = 16) -> list[float | None]:
        import torch

        results: list[float | None] = [None] * len(responses)
        valid_indices = []
        valid_texts = []
        for idx, (msgs, resp) in enumerate(zip(messages_list, responses)):
            if invalid_reason_v3(resp):
                continue
            hist = reward_messages(msgs, resp)
            txt = self.tokenizer.apply_chat_template(hist, tokenize=False, add_generation_prompt=False)
            valid_indices.append(idx)
            valid_texts.append(txt)

        for start in range(0, len(valid_texts), batch_size):
            chunk = valid_texts[start : start + batch_size]
            idxs = valid_indices[start : start + batch_size]
            enc = self.tokenizer(
                chunk, return_tensors='pt', padding=True, truncation=True, max_length=1408, add_special_tokens=False
            ).to('cuda')
            with torch.inference_mode():
                logits = self.model(**enc).logits.float().reshape(-1).cpu().tolist()
            for idx, val in zip(idxs, logits):
                if not math.isfinite(val):
                    raise ValueError('Non-finite Skywork-8B reward output')
                results[idx] = float(val)
        return results


class Qwen8BPermRubricJudge:
    """Single-forward-pass expected logit PERM dual-perspective judge using frozen Qwen3-8B (4-bit NF4)."""

    def __init__(self, model_path: str | Path, *, load_in_4bit: bool = True, dtype_name: str = 'bfloat16'):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.model_path = str(model_path)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path, trust_remote_code=False)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = 'left'

        self.score_token_ids = []
        for digit in ('1', '2', '3', '4', '5'):
            ids = self.tokenizer.encode(digit, add_special_tokens=False)
            if len(ids) != 1:
                raise ValueError(f'Digit {digit!r} did not map to a single token: {ids}')
            self.score_token_ids.append(ids[0])

        dtype = torch.bfloat16 if dtype_name == 'bfloat16' else torch.float16
        kwargs: dict = dict(trust_remote_code=False, torch_dtype=dtype, attn_implementation='sdpa')
        if load_in_4bit:
            kwargs['quantization_config'] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type='nf4',
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype,
            )
            kwargs['device_map'] = {'': 0}
        self.model = AutoModelForCausalLM.from_pretrained(self.model_path, **kwargs)
        if not load_in_4bit:
            self.model.to('cuda')
        self.model.eval()
        self.model.requires_grad_(False)

    def _build_judge_prompt(self, rubric_sys: str, messages: list[dict], response: str) -> str:
        hist_str = _format_dialogue_history(messages)
        user_body = (
            f"【对话历史】\n{hist_str}\n\n"
            f"【待评审助手回复】\n{response.strip()}\n\n"
            "请只输出1到5中的一个整数评分："
        )
        msgs = [{'role': 'system', 'content': rubric_sys}, {'role': 'user', 'content': user_body}]
        try:
            return self.tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            return self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def _score_rubric(
        self, rubric_sys: str, messages_list: list[list[dict]], responses: list[str], valid_mask: list[bool], batch_size: int
    ) -> list[float | None]:
        import torch
        import torch.nn.functional as F

        out: list[float | None] = [None] * len(responses)
        valid_indices = [i for i, ok in enumerate(valid_mask) if ok]
        prompts = [
            self._build_judge_prompt(rubric_sys, messages_list[i], responses[i]) for i in valid_indices
        ]
        score_ids_t = torch.tensor(self.score_token_ids, dtype=torch.long, device='cuda')
        weights_t = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0], dtype=torch.float32, device='cuda')

        for start in range(0, len(prompts), batch_size):
            chunk = prompts[start : start + batch_size]
            idxs = valid_indices[start : start + batch_size]
            enc = self.tokenizer(
                chunk, return_tensors='pt', padding=True, truncation=True, max_length=1536, add_special_tokens=False
            ).to('cuda')
            with torch.inference_mode():
                try:
                    logits = self.model(**enc, use_cache=False, logits_to_keep=1).logits[:, -1, :]
                except TypeError:
                    logits = self.model(**enc, use_cache=False).logits[:, -1, :]
                sel = logits.index_select(dim=-1, index=score_ids_t).float()
                probs = F.softmax(sel, dim=-1)
                expected_1_5 = (probs * weights_t).sum(dim=-1)
                norm_0_1 = ((expected_1_5 - 1.0) / 4.0).clamp(0.0, 1.0).cpu().tolist()
            for idx, val in zip(idxs, norm_0_1):
                if not math.isfinite(val):
                    raise ValueError('Non-finite PERM rubric score')
                out[idx] = float(val)
        return out

    def score_batch(
        self, messages_list: list[list[dict]], responses: list[str], batch_size: int = 16
    ) -> tuple[list[float | None], list[float | None]]:
        valid_mask = [invalid_reason_v3(r) is None for r in responses]
        r_emp = self._score_rubric(SUPPORTER_RUBRIC_SYSTEM, messages_list, responses, valid_mask, batch_size)
        r_seek = self._score_rubric(SEEKER_RUBRIC_SYSTEM, messages_list, responses, valid_mask, batch_size)
        return r_emp, r_seek
