"""Frozen GDPO data contracts; no model or network dependency."""
import copy
import importlib.util
import json
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / 'experiments/qwen3_bonus/gdpo_data.py'


def module():
    assert MODULE.is_file(), 'GDPO preparation module has not been implemented'
    spec = importlib.util.spec_from_file_location('gdpo_data_under_test', MODULE)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


class CharacterTokenizer:
    """Conservative deterministic test tokenizer; production must load Qwen tokenizer."""
    def apply_chat_template(self, messages, **kwargs):
        return list(range(sum(len(m['content']) for m in messages) + 20))

    def encode(self, text, **kwargs):
        return list(text)


def source_records(count=500):
    # Distinct CJK spans keep the source overlap detector meaningfully exercised.
    return [{'id': i, 'messages': [
        {'role': 'user', 'content': ''.join(chr(0x4e00 + i * 26 + k) for k in range(26))},
        {'role': 'assistant', 'content': '我听到了。'}], 'normalizedTag': '合成测试'}
        for i in range(count)]


def build():
    return module().build_rows(source_records(), CharacterTokenizer())


def test_balanced_deterministic_whole_source_split():
    splits, pairs, audit = build()
    assert (splits, pairs, audit) == build()
    for split, count in [('train', 64), ('dev', 8), ('test', 20)]:
        assert Counter(r['category'] for r in splits[split]) == dict.fromkeys(
            ['listening', 'delivery', 'context', 'grounding'], count)
    ids = [r['dialogue_id'] for rows in splits.values() for r in rows]
    assert len(ids) == len(set(ids)) == 368
    assert len(pairs) == 20
    assert len({p['dialogue_id'] for p in pairs} & set(ids)) == 0
    assert sum(p['program_checkable'] for p in pairs) >= 10
    assert all(not p['reviewed'] and p['review_type'] == 'model' for p in pairs)
    assert Counter(p['expected'] for p in pairs) == {'a': 10, 'b': 10}


def test_reserved_ids_and_utterances_are_excluded():
    m = module()
    rows, _, _ = m.build_rows(source_records(), CharacterTokenizer(),
                             reserved_ids={'psydt-0'}, reserved_texts=[source_records()[1]['messages'][0]['content']])
    assert not {'psydt-0', 'psydt-1'} & {r['dialogue_id'] for rs in rows.values() for r in rs}


def test_validation_rejects_overlaps_and_overlength():
    m = module()
    splits, pairs, _ = build()
    bad = copy.deepcopy(splits)
    bad['dev'][0]['dialogue_id'] = bad['train'][0]['dialogue_id']
    with pytest.raises(ValueError, match='dialogue'):
        m.validate_dataset(bad, pairs, CharacterTokenizer())
    bad = copy.deepcopy(splits)
    bad['dev'][0]['prompt'] = copy.deepcopy(bad['train'][0]['prompt'])
    with pytest.raises(ValueError, match='duplicate'):
        m.validate_dataset(bad, pairs, CharacterTokenizer())
    bad = copy.deepcopy(splits)
    bad['train'][0]['prompt'][-1]['content'] += '很' * 1000
    with pytest.raises(ValueError, match='768'):
        m.validate_dataset(bad, pairs, CharacterTokenizer())


def test_reward_projection_has_no_semantic_reference_leakage():
    m = module()
    splits, _, _ = build()
    row = splits['train'][0]
    row['reference'] = 'MUST_NOT_LEAK_REFERENCE'
    row['requirements'] = ['MUST_NOT_LEAK_SEMANTIC_REQUIREMENTS']
    projected = m.parquet_row(row, 0)
    encoded = json.dumps(projected, ensure_ascii=False)
    assert 'MUST_NOT_LEAK' not in encoded
    assert set(projected['extra_info']) == {'id', 'dialogue_id', 'messages', 'category', 'constraints'}
    assert projected['reward_model'] == {'style': 'rule', 'ground_truth': ''}


def test_immutable_write_accepts_identical_and_rejects_changed(tmp_path):
    m = module()
    target = tmp_path / 'frozen.json'
    m.immutable_write(target, b'original')
    m.immutable_write(target, b'original')
    with pytest.raises(FileExistsError):
        m.immutable_write(target, b'changed')
    assert target.read_bytes() == b'original'


def test_frozen_artifacts_real_tokenizer_audit_and_parquet_schema():
    module()
    data = ROOT / 'experiments/qwen3_bonus/artifacts/gdpo-20261024/data'
    if not (data / 'dataset_manifest.json').is_file():
        pytest.skip('Generate the frozen GDPO dataset to verify the real-tokenizer audit')
    manifest = json.loads((data / 'dataset_manifest.json').read_text())
    assert manifest['tokenizer']['real_tokenizer'] is True
    assert manifest['audit']['max_prompt_tokens'] <= 768
    assert manifest['audit']['cross_split_near_duplicates'] == 0
    for split, expected in [('train', 256), ('dev', 32), ('test', 80)]:
        rows = [json.loads(s) for s in (data / f'response_{split}.jsonl').read_text().splitlines()]
        assert len(rows) == expected
        assert all('reference' not in row for row in rows)
    assert (data / 'response_train.parquet').is_file()
    assert (data / 'response_dev.parquet').is_file()
