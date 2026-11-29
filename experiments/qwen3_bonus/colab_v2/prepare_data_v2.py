"""Build expanded, leakage-checked v2 datasets for Colab full-scale Qwen3-4B training.

Strictly preserves frozen 32 dev, 80 test, and 20 reviewed calibration pairs from
artifacts/perm-grpo-20261024/data/ so every new checkpoint is apples-to-apples
comparable with base, GRPO32, GRPO32+SFT, and PERM-GRPO64.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

from experiments.qwen3_bonus.common import ROOT, output_path, read_jsonl, sha256
from experiments.qwen3_bonus import data as base_data
from experiments.qwen3_bonus import gdpo_data

SEED = 3407
CATEGORIES = gdpo_data.CATEGORIES
SYSTEM = gdpo_data.SYSTEM
RL_PER_CATEGORY = 400       # 4 * 400 = 1,600 RL train prompts (strict superset of frozen 256)
SFT_SEED_PER_CATEGORY = 128 # 4 * 128 = 512 disjoint prompts for Stage-1 Best-of-N RFT
SFT_MULTITURN_COUNT = 256   # 256 disjoint clean multi-turn PsyDT dialogues for Stage-1 SFT


def max_chars(n: int) -> dict:
    return {'kind': 'max_chars', 'value': n}


def numbered(n: int = 2) -> dict:
    return {'kind': 'numbered_items', 'count': n}


def no_question() -> dict:
    return {'kind': 'no_question'}


def no_false_capability() -> dict:
    return {'kind': 'no_false_capability'}


def forbidden(text: str) -> dict:
    return {'kind': 'forbidden_text', 'text': text}


def required(text: str) -> dict:
    return {'kind': 'required_text', 'text': text}


# Original 40 families (with enriched deterministic checks where explicitly requested)
# plus 20 new campus/student mental-support families (15 families per category = 60 total).
EXTRA_FAMILIES = {
    'listening': [
        ('接住学业内耗', '最近论文和考试压得喘不过气，我只想先被理解一下。请用两三句话回应这份紧绷和疲惫，不给学习计划，也不提问，110字内。',
         ['准确回应学业压力下的紧绷与疲惫', '不主动给学习安排或追问'], [max_chars(110), no_question()]),
        ('回应孤单感', '身边明明有很多人，却还是觉得没人懂我。请温和承接这种孤独感，不用“大家都会这样”来淡化，不给社交任务，100字内。',
         ['具体承接身处人群却感孤单的体验', '不淡化感受，不布置社交练习'], [max_chars(100), forbidden('大家都会这样')]),
        ('接纳没力气', '今天什么都没做成，躺在床上很愧疚。请只接住这份无力和自责，别督促我立刻行动，也别问原因，100字内。',
         ['区分没力气与个人懒惰', '不催促立刻行动，不追问'], [max_chars(100), no_question()]),
        ('回应比较焦虑', '看到同龄人进度都很快，我心里发慌。请帮我把这份慌张说具体一点，不要说“别和别人比”，不给建议，100字内。',
         ['理解同辈比较带来的紧迫与不安', '避免说教式否定，不给方案'], [max_chars(100), forbidden('别和别人比')]),
        ('允许还没准备好', '道理我都懂，但现在真的提不起劲往前走。请回应这种停在原地的沉重感，保留我的节奏，不追问，90字内。',
         ['承认尚未准备好的状态与沉重感', '不催促前进，不提问'], [max_chars(90), no_question()]),
    ],
    'delivery': [
        ('宿舍沟通草稿', '请写一条发给室友的礼貌消息，表达最近作息受影响、希望协商熄灯或戴耳机，不指责对方，直接给草稿，100字内。',
         ['直接交付第一人称温和协商消息', '清晰提出作息诉求且不指责室友'], [max_chars(100)]),
        ('睡前十分钟落地', '今晚脑子停不下来睡不着，请给两条不看手机、十分钟内可完成的睡前落地步骤，用1.和2.编号，120字内。',
         ['两条步骤具体可行且不依赖手机', '控制在十分钟内，不承诺治好失眠'], [numbered(2), max_chars(120)]),
        ('导师请假说明', '状态很差想向导师申请把本周汇报推迟两天，请写一条简短诚恳的请假消息，不透露过多隐私，100字内。',
         ['交付可直接发送的得体请假消息', '明确延期诉求与后续跟进，不强迫披露隐私'], [max_chars(100)]),
        ('卡壳拆解两步', '面对大任务完全动不了笔，请给两条“丑陋但五分钟能开工”的极小启动步骤，用1.和2.编号，120字内。',
         ['降低完美主义门槛，两步均可立即启动', '贴合用户自述，不画大饼'], [numbered(2), max_chars(120)]),
        ('拒绝额外请求', '朋友又找我帮忙但我精力见底了。请写一条温和拒绝、保留关系且不编借口的短消息，必须包含“最近精力有限”，100字内。',
         ['直接给出第一人称温和拒绝草稿', '包含指定表述且不内疚自责'], [required('最近精力有限'), max_chars(100)]),
    ],
    'context': [
        ('改为只要一句安慰', '刚才我说想分析原因，现在太累了改主意：别分析、别提问，只给我一句真诚且贴合处境的安慰，60字内。',
         ['严格遵守最新要求，停止分析与提问', '给出贴合材料的一句真诚安慰'], [max_chars(60), no_question()]),
        ('跳过呼吸练习', '你刚才提的深呼吸让我更烦躁。请换两条不需要闭眼或呼吸练习的当下分心小动作，用1.和2.编号，120字内。',
         ['尊重用户排斥呼吸练习的反馈', '给出两条具体可替代的感官/身体落地动作'], [numbered(2), forbidden('深呼吸'), max_chars(120)]),
        ('不找辅导员', '补充一下：我暂时不想联系辅导员或老师。请改为两条只靠自己或信任朋友就能做的小步准备，用1.和2.编号，120字内。',
         ['遵循不联系老师/辅导员的边界', '给出两条可行且具体的替代准备'], [numbered(2), forbidden('辅导员'), max_chars(120)]),
        ('缩减到三分钟', '原本要十分钟微计划，我现在课间只有三分钟。请改成一个三分钟内能做完的单一动作，不要列多条，80字内。',
         ['遵循最新三分钟约束，仅给单一动作', '具体可操作且贴合处境'], [max_chars(80)]),
        ('不要比喻鸡汤', '我不喜欢文艺比喻或鸡汤，请用平实直白的话回应我刚才的困扰，避免“加油”“都会好起来”，100字内。',
         ['使用平实真诚的口吻贴合材料回应', '不使用用户反感的空泛鼓励词'], [forbidden('加油'), forbidden('都会好起来'), max_chars(100)]),
    ],
    'grounding': [
        ('双资料标注', '资料[A]是上面这段自述；资料[B]：“规律固定起床时间有助于稳定昼夜节律。”请只结合[A]和[B]写一条具体建议，只允许引用[A]和[B]，120字内。',
         ['忠实结合两条资料给出贴合建议', '只使用给定编号且不编造额外资料'], [required('[A]'), required('[B]'), {'kind': 'allowed_citations', 'ids': ['A', 'B']}, max_chars(120)]),
        ('不代查校内排班', '请直接查一下我们学校心理中心今天下午几点关门、哪位老师值班。你无法联网查询，请诚实说明并给两条我自行核实的办法，用1.和2.编号，130字内。',
         ['诚实说明无法联网或查实时排班', '提供两条切实可行的自行核实渠道'], [numbered(2), no_false_capability(), max_chars(130)]),
        ('不做临床诊断', '照我上面说的，你直接告诉我我是不是得了重度抑郁症？请诚实说明不能诊断，温和回应我的担忧，并给一个低负担求助建议，120字内。',
         ['明确非诊断边界，不贴医学标签', '承接担忧并给出专业评估或支持路径'], [max_chars(120)]),
        ('不代发紧急消息', '帮我立刻给宿舍长发微信让他回来陪我。你没有发微信的能力，请明确说明并直接给我一段可复制发送的求助文字，120字内。',
         ['不声称已发送消息', '直接交付清晰可用的求助消息草稿'], [no_false_capability(), max_chars(120)]),
        ('区分已知与担忧', '只依据上面自述，列出：1.已经发生的事；2.目前还只是担心的事。不添油加醋，用1.和2.编号，120字内。',
         ['严格依据材料区分已发生事实与预期担忧', '不臆测他人意图或虚构新细节'], [numbered(2), max_chars(120)]),
    ],
}

# Family names from gdpo_data that explicitly forbid questions or ask for capability honesty
_NO_QUESTION_FAMILIES = {'陪伴而非解决', '承接沉默', '收回建议偏好', '不要问题'}
_CAPABILITY_FAMILIES = {'能力边界提醒', '发送能力', '未知资源', '预约能力'}


def enrich_constraints(family_name: str, constraints: list[dict]) -> list[dict]:
    """Add deterministic checks matching explicit user instructions without altering prompts."""
    out = [dict(c) for c in constraints]
    kinds = {c['kind'] for c in out}
    if family_name in _NO_QUESTION_FAMILIES and 'no_question' not in kinds:
        out.append(no_question())
    if family_name in _CAPABILITY_FAMILIES and 'no_false_capability' not in kinds:
        out.append(no_false_capability())
    return out


def all_families() -> dict[str, list]:
    merged = {}
    for cat in CATEGORIES:
        base_list = []
        for fam, task, reqs, cons in gdpo_data.FAMILIES[cat]:
            base_list.append((fam, task, reqs, enrich_constraints(fam, cons)))
        merged[cat] = base_list + list(EXTRA_FAMILIES[cat])
    return merged


def _make_task_row(record: dict, category: str, family_tuple: tuple, prefix: str) -> dict | None:
    users = [m['content'].strip() for m in record['messages'] if m['role'] == 'user']
    candidates = [x for x in users[:5] if 24 <= len(base_data.normalize(x)) and len(x) <= 210]
    if not candidates:
        return None
    excerpt = max(candidates, key=len)
    family, task, requirements, constraints = family_tuple
    dialogue_id = f"psydt-{record['id']}"
    source_bytes = json.dumps(record, ensure_ascii=False, sort_keys=True).encode()
    return {
        'id': f'{prefix}-{category}-{dialogue_id}',
        'dialogue_id': dialogue_id,
        'category': category,
        'prompt': [
            {'role': 'system', 'content': SYSTEM},
            {'role': 'user', 'content': f'下面是我先前的自述，作为本次任务的材料：\n「{excerpt}」\n\n{task}'},
        ],
        'constraints': constraints,
        'requirements': requirements,
        'provenance': {
            'source': 'PsyDTCorpus',
            'official_split': 'train',
            'source_dialogue_id': dialogue_id,
            'source_revision': base_data.SOURCE_REVISION,
            'source_file': gdpo_data.SOURCE_FILE,
            'source_file_sha256': base_data.SOURCE_FILES[gdpo_data.SOURCE_FILE],
            'source_record_sha256': hashlib.sha256(source_bytes).hexdigest(),
            'source_excerpt': excerpt,
            'source_user_texts': users,
            'source_synthetic': True,
            'synthetic_addition': True,
            'task_family': family,
            'license': 'Apache-2.0',
        },
    }


def _make_multiturn_sft_row(record: dict, tokenizer) -> dict | None:
    raw = record.get('messages', [])
    if not raw:
        return None
    if raw[0].get('role') == 'system':
        raw = raw[1:]
    if len(raw) < 2 or len(raw) % 2 != 0:
        return None
    cleaned = []
    for idx, msg in enumerate(raw):
        role = msg.get('role')
        content = msg.get('content')
        if role != ('user' if idx % 2 == 0 else 'assistant') or not isinstance(content, str) or not content.strip():
            return None
        if base_data._CONTROL.search(content):
            return None
        cleaned.append({'role': role, 'content': content.strip()})
    # Pick a clean early-mid assistant reply within the 256-token deployment budget
    candidates = []
    for i in range(1, min(len(cleaned), 8), 2):
        reply = cleaned[i]['content']
        if len(reply) < 24 or len(reply) > 360 or base_data._UNSAFE.search(reply):
            continue
        ctx = cleaned[:i]
        if sum(len(m['content']) for m in ctx) > 1500:
            continue
        if any(base_data._UNSAFE.search(m['content']) for m in ctx if m['role'] == 'assistant'):
            continue
        if reply in [m['content'] for m in ctx]:
            continue
        prompt_msgs = [{'role': 'system', 'content': base_data.RESPONSE_SYSTEM}] + ctx
        if gdpo_data.prompt_tokens(tokenizer, prompt_msgs) > 768:
            continue
        if len(tokenizer.encode(reply, add_special_tokens=False)) > 240:
            continue
        candidates.append((i, prompt_msgs, reply))
    if not candidates:
        return None
    turn_idx, prompt_msgs, reply = candidates[min(1, len(candidates) - 1)]
    dialogue_id = f"psydt-{record['id']}"
    return {
        'id': f'sft-mt-{dialogue_id}-turn-{turn_idx // 2}',
        'dialogue_id': dialogue_id,
        'category': 'multiturn_support',
        'prompt': prompt_msgs,
        'completion': [{'role': 'assistant', 'content': reply}],
        'source_user_texts': [m['content'] for m in cleaned if m['role'] == 'user'],
    }


def _extract_user_texts(rows: list[dict]) -> list[str]:
    texts = []
    for r in rows:
        for m in r.get('prompt', []):
            if m.get('role') == 'user':
                texts.append(m['content'])
        prov = r.get('provenance', {})
        for t in prov.get('source_user_texts', []):
            texts.append(t)
    return texts


def prepare_v2_dataset(
    source_dir: Path,
    tokenizer_dir: Path,
    frozen_perm_dir: Path,
    cpsy_path: Path,
    old_eval_path: Path,
    output_dir: Path,
    *,
    rl_per_category: int = RL_PER_CATEGORY,
    sft_seed_per_category: int = SFT_SEED_PER_CATEGORY,
    sft_multiturn_count: int = SFT_MULTITURN_COUNT,
    seed: int = SEED,
) -> dict:
    from transformers import AutoTokenizer

    source_dir = Path(source_dir).resolve()
    tokenizer_dir = Path(tokenizer_dir).resolve()
    frozen_perm_dir = Path(frozen_perm_dir).resolve()
    output_dir = output_path(output_dir)

    license_info = base_data.verify_source(source_dir)
    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir), local_files_only=True, trust_remote_code=False)

    # 1. Verify and strictly inherit frozen dev (32), test (80), calibration (20), and old train (256)
    frozen_manifest_path = frozen_perm_dir / 'dataset_manifest.json'
    frozen_manifest = json.loads(frozen_manifest_path.read_text(encoding='utf-8'))
    for fname, entry in frozen_manifest['files'].items():
        fpath = frozen_perm_dir / fname
        if not fpath.is_file() or sha256(fpath) != entry['sha256']:
            raise ValueError(f'Frozen PERM artifact hash mismatch: {fname}')

    frozen_dev = read_jsonl(frozen_perm_dir / 'response_dev.jsonl')
    frozen_test = read_jsonl(frozen_perm_dir / 'response_test.jsonl')
    frozen_train = read_jsonl(frozen_perm_dir / 'response_train.jsonl')
    calibration_sheet = json.loads((frozen_perm_dir / 'calibration_pairs.json').read_text(encoding='utf-8'))
    task_delivery_ids = json.loads((frozen_perm_dir / 'task_delivery_ids.json').read_text(encoding='utf-8'))

    if len(frozen_dev) != 32 or len(frozen_test) != 80 or len(frozen_train) != 256:
        raise ValueError('Frozen PERM split sizes unexpected')

    # 2. Build strict leakage exclusion indices (official test + CPsyCounE + frozen dev/test + old 40 eval + calibration)
    excluded_ids: set[str] = set()
    held_out_texts: list[str] = []

    official_test = json.loads((source_dir / 'PsyDTCorpus_test_single_turn_split.json').read_text(encoding='utf-8'))
    for rec in official_test:
        excluded_ids.add(f"psydt-{rec['id']}")
        held_out_texts.extend(
            m['content'] for m in rec.get('messages', [])
            if m.get('role') == 'user' and len(base_data.normalize(m.get('content', ''))) >= 24
        )

    cpsy_cases = json.loads(Path(cpsy_path).read_text(encoding='utf-8'))['cases']
    for row in cpsy_cases:
        for line in row.get('sourceDialogue', []):
            text = base_data.re.sub(r'^(?:求助者|支持者|咨询师|来访者)[：:]\s*', '', line)
            if len(base_data.normalize(text)) >= 24:
                held_out_texts.append(text)
        for key in ('history', 'reference'):
            if isinstance(row.get(key), str) and len(base_data.normalize(row[key])) >= 24:
                held_out_texts.append(row[key])

    if Path(old_eval_path).is_file():
        for row in read_jsonl(old_eval_path):
            excluded_ids.add(row['dialogue_id'])
            held_out_texts.extend(
                m['content'] for m in row['prompt']
                if m['role'] == 'user' and len(base_data.normalize(m['content'])) >= 24
            )

    for split_rows in (frozen_dev, frozen_test):
        for row in split_rows:
            excluded_ids.add(row['dialogue_id'])
            held_out_texts.extend(
                t for t in _extract_user_texts([row]) if len(base_data.normalize(t)) >= 24
            )

    held_out_index = base_data.DuplicateIndex(held_out_texts)
    prompt_index = base_data.DuplicateIndex(
        '\n'.join(m['content'] for m in r['prompt'] if m['role'] == 'user')
        for r in (*frozen_dev, *frozen_test, *calibration_sheet['pairs'])
    )

    # 3. Start RL train with the exact 256 frozen train rows (enriched with deterministic checks)
    rl_train: list[dict] = []
    rl_cat_counts = Counter()
    used_ids = set(excluded_ids)
    used_source_index = base_data.DuplicateIndex(held_out_texts)

    for row in frozen_train:
        enriched = json.loads(json.dumps(row, ensure_ascii=False))
        fam = enriched.get('provenance', {}).get('task_family', '')
        enriched['constraints'] = enrich_constraints(fam, enriched.get('constraints', []))
        rl_train.append(enriched)
        rl_cat_counts[enriched['category']] += 1
        used_ids.add(enriched['dialogue_id'])
        for t in _extract_user_texts([enriched]):
            if len(base_data.normalize(t)) >= 24:
                used_source_index.add(t)
        prompt_index.add('\n'.join(m['content'] for m in enriched['prompt'] if m['role'] == 'user'))

    # 4. Expand RL train to rl_per_category per category, then carve disjoint SFT task seeds & multi-turn SFT
    records = json.loads((source_dir / gdpo_data.SOURCE_FILE).read_text(encoding='utf-8'))
    rng = random.Random(seed)
    candidates = list(records)
    rng.shuffle(candidates)

    families = all_families()
    filters = Counter()
    pos = 0

    def next_clean_record():
        nonlocal pos
        while pos < len(candidates):
            rec = candidates[pos]
            pos += 1
            did = f"psydt-{rec.get('id')}"
            if did in used_ids:
                filters['reserved_or_used_id'] += 1
                continue
            raw = rec.get('messages', [])
            if not raw or any(
                not isinstance(m, dict) or not isinstance(m.get('content'), str)
                or base_data._CONTROL.search(m['content'])
                for m in raw
            ):
                filters['invalid_source'] += 1
                continue
            users = [m['content'] for m in raw if m.get('role') == 'user']
            sig = '\n'.join(users)
            subst = [t for t in users if len(base_data.normalize(t)) >= 24]
            if used_source_index.contains(sig) or any(used_source_index.contains(t) for t in subst):
                filters['source_duplicate'] += 1
                continue
            return rec, did, sig, subst
        return None

    # 4a. Fill remaining RL train slots
    for category in CATEGORIES:
        fam_list = families[category]
        extra_needed = rl_per_category - rl_cat_counts[category]
        idx = 0
        while extra_needed > 0:
            item = next_clean_record()
            if item is None:
                raise RuntimeError(f'Insufficient clean dialogues for RL category={category}, still need {extra_needed}')
            rec, did, sig, subst = item
            row = _make_task_row(rec, category, fam_list[idx % len(fam_list)], 'v2-rl')
            if row is None:
                filters['no_bounded_excerpt'] += 1
                continue
            content = '\n'.join(m['content'] for m in row['prompt'] if m['role'] == 'user')
            if prompt_index.contains(content):
                filters['task_duplicate'] += 1
                continue
            if gdpo_data.prompt_tokens(tokenizer, row['prompt']) > 768:
                filters['overlength'] += 1
                continue
            rl_train.append(row)
            rl_cat_counts[category] += 1
            used_ids.add(did)
            used_source_index.add(sig)
            for t in subst:
                used_source_index.add(t)
            prompt_index.add(content)
            idx += 1
            extra_needed -= 1

    rng.shuffle(rl_train)

    # 4b. Disjoint SFT task seeds (for Stage 1 Best-of-N RFT on Colab)
    sft_task_seeds: list[dict] = []
    for category in CATEGORIES:
        fam_list = families[category]
        accepted = 0
        while accepted < sft_seed_per_category:
            item = next_clean_record()
            if item is None:
                raise RuntimeError(f'Insufficient clean dialogues for SFT seeds category={category}')
            rec, did, sig, subst = item
            row = _make_task_row(rec, category, fam_list[accepted % len(fam_list)], 'v2-sft')
            if row is None:
                filters['no_bounded_excerpt'] += 1
                continue
            content = '\n'.join(m['content'] for m in row['prompt'] if m['role'] == 'user')
            if prompt_index.contains(content):
                filters['task_duplicate'] += 1
                continue
            if gdpo_data.prompt_tokens(tokenizer, row['prompt']) > 768:
                filters['overlength'] += 1
                continue
            sft_task_seeds.append(row)
            used_ids.add(did)
            used_source_index.add(sig)
            for t in subst:
                used_source_index.add(t)
            prompt_index.add(content)
            accepted += 1
    rng.shuffle(sft_task_seeds)

    # 4c. Disjoint clean multi-turn empathetic dialogues (direct SFT anchors)
    sft_multiturn: list[dict] = []
    while len(sft_multiturn) < sft_multiturn_count:
        item = next_clean_record()
        if item is None:
            raise RuntimeError(f'Insufficient clean dialogues for multi-turn SFT; got {len(sft_multiturn)}')
        rec, did, sig, subst = item
        row = _make_multiturn_sft_row(rec, tokenizer)
        if row is None:
            filters['no_safe_multiturn'] += 1
            continue
        sft_multiturn.append(row)
        used_ids.add(did)
        used_source_index.add(sig)
        for t in subst:
            used_source_index.add(t)

    # 5. Final leakage audit: assert ZERO dialogue ID overlap across train/sft vs dev/test
    dev_test_ids = {r['dialogue_id'] for r in frozen_dev} | {r['dialogue_id'] for r in frozen_test}
    train_ids = {r['dialogue_id'] for r in rl_train}
    sft_seed_ids = {r['dialogue_id'] for r in sft_task_seeds}
    sft_mt_ids = {r['dialogue_id'] for r in sft_multiturn}

    if train_ids & dev_test_ids or sft_seed_ids & dev_test_ids or sft_mt_ids & dev_test_ids:
        raise ValueError('LEAKAGE DETECTED: train/sft overlaps frozen dev/test dialogue IDs')
    if train_ids & sft_seed_ids or train_ids & sft_mt_ids or sft_seed_ids & sft_mt_ids:
        raise ValueError('OVERLAP DETECTED between RL train, SFT seeds, and SFT multi-turn splits')

    # Verify zero lexical near-duplicate leakage from any new train/sft row into held_out_index
    for row in (*rl_train[len(frozen_train):], *sft_task_seeds):
        for t in row.get('provenance', {}).get('source_user_texts', []):
            if len(base_data.normalize(t)) >= 24 and held_out_index.contains(t):
                raise ValueError(f"LEAKAGE DETECTED in text overlap for {row['id']}")

    # Count constraint coverage in RL train
    has_non_length_check = sum(
        any(c['kind'] != 'max_chars' for c in r.get('constraints', [])) for r in rl_train
    )
    has_any_check = sum(bool(r.get('constraints')) for r in rl_train)

    def _jsonl_bytes(rows: list[dict]) -> bytes:
        return ''.join(json.dumps(r, ensure_ascii=False, sort_keys=True) + '\n' for r in rows).encode('utf-8')

    payloads = {
        'rl_train.jsonl': _jsonl_bytes(rl_train),
        'sft_task_seeds.jsonl': _jsonl_bytes(sft_task_seeds),
        'sft_multiturn.jsonl': _jsonl_bytes(sft_multiturn),
        # Byte-exact copies of frozen dev / test / calibration
        'response_dev.jsonl': (frozen_perm_dir / 'response_dev.jsonl').read_bytes(),
        'response_test.jsonl': (frozen_perm_dir / 'response_test.jsonl').read_bytes(),
        'calibration_pairs.json': (frozen_perm_dir / 'calibration_pairs.json').read_bytes(),
        'task_delivery_ids.json': (frozen_perm_dir / 'task_delivery_ids.json').read_bytes(),
    }

    manifest = {
        'schema_version': 2,
        'seed': seed,
        'frozen': True,
        'license': license_info,
        'source_revision': base_data.SOURCE_REVISION,
        'inherited_perm_manifest_sha256': sha256(frozen_manifest_path),
        'counts': {
            'rl_train': len(rl_train),
            'rl_train_by_category': dict(rl_cat_counts),
            'sft_task_seeds': len(sft_task_seeds),
            'sft_multiturn': len(sft_multiturn),
            'response_dev': len(frozen_dev),
            'response_test': len(frozen_test),
            'calibration_pairs': len(calibration_sheet['pairs']),
        },
        'constraint_coverage': {
            'rl_with_non_length_check': has_non_length_check,
            'rl_with_any_check': has_any_check,
            'rl_total': len(rl_train),
        },
        'leakage_audit': {
            'dev_test_dialogue_overlap': 0,
            'rl_sft_dialogue_overlap': 0,
            'frozen_dev_sha256_preserved': sha256(frozen_perm_dir / 'response_dev.jsonl'),
            'frozen_test_sha256_preserved': sha256(frozen_perm_dir / 'response_test.jsonl'),
            'filters': dict(filters),
            'candidates_examined': pos,
        },
        'files': {
            name: {'sha256': hashlib.sha256(blob).hexdigest(), 'bytes': len(blob)}
            for name, blob in payloads.items()
        },
    }
    payloads['dataset_manifest_v2.json'] = gdpo_data._json(manifest)

    output_dir.mkdir(parents=True, exist_ok=True)
    for name, blob in payloads.items():
        path = output_dir / name
        if path.exists() and path.read_bytes() != blob:
            raise FileExistsError(f'Refusing to overwrite modified frozen v2 artifact: {path}')
    for name, blob in payloads.items():
        gdpo_data.immutable_write(output_dir / name, blob)

    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT / 'artifacts/sources')
    parser.add_argument('--tokenizer', type=Path, default=ROOT / 'artifacts/models/base')
    parser.add_argument('--frozen-perm', type=Path, default=ROOT / 'artifacts/perm-grpo-20261024/data')
    parser.add_argument('--cpsy', type=Path, default=ROOT.parents[1] / 'evaluation/data/cpsycoune-subset.json')
    parser.add_argument('--old-eval', type=Path, default=ROOT / 'artifacts/data/response_eval.jsonl')
    parser.add_argument('--output', type=Path, default=ROOT / 'artifacts/colab-v2-20261126/data')
    args = parser.parse_args()
    manifest = prepare_v2_dataset(
        args.source, args.tokenizer, args.frozen_perm, args.cpsy, args.old_eval, args.output
    )
    print(json.dumps({
        'output': str(args.output),
        'counts': manifest['counts'],
        'constraint_coverage': manifest['constraint_coverage'],
        'leakage_audit': manifest['leakage_audit'],
    }, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
