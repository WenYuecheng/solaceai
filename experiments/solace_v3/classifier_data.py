"""Freeze synthetic classification data and package only the CUDA training inputs."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from apps.offline.emotion_prompt import emotion_messages
from experiments.qwen3_bonus.data import DuplicateIndex
from experiments.solace_v3.classifier_assets import LABELS, SEED, read_jsonl, sha256, write_json, BASE_REVISION

V3 = Path(__file__).resolve().parent
BONUS = V3.parent / 'qwen3_bonus' / 'artifacts'
SOURCES = {
    'pool': (BONUS / 'data/classification_train.jsonl', 300, 'aaabb4ff707f6ca3f6c8227fc004cced1c75bc36aa4e67a92bc19dec632fb16f'),
    'regression': (BONUS / 'data/classification_eval.jsonl', 100, 'ef7e9999aebe7e75fea99e3e47a729960b2306db79370e6cdb3586d3d7558a53'),
    'challenge': (BONUS / 'quick-eval-20261023/classification-cases.jsonl', 10, '067ad05acd35a6a7a21fc8fd95cdb601fdcb77defb60e6f534e9c31b59a4fbc1'),
}


def split_examples(rows: list[dict], dev_per_label: int = 30) -> tuple[list[dict], list[dict]]:
    dev_ids = set()
    for label in LABELS:
        pool = [row for row in rows if row['label'] == label]
        ordered = sorted(pool, key=lambda row: (hashlib.sha256(f"{SEED}:{row['id']}".encode()).digest(), row['id']))
        dev_ids.update(row['id'] for row in ordered[:dev_per_label])
    return ([row for row in rows if row['id'] not in dev_ids],
            [row for row in rows if row['id'] in dev_ids])


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open('w', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(',', ':')) + '\n')


def examples(name: str) -> list[dict]:
    path, per_label, expected = SOURCES[name]
    if sha256(path) != expected:
        raise ValueError(f'Frozen source hash mismatch: {name}')
    rows = []
    for source in read_jsonl(path):
        label = source['completion'][0]['content'] if name == 'pool' else source['expected']
        raw = source['prompt'][-1]['content']
        messages = emotion_messages(raw)
        rows.append({'id': source['id'], 'label': label, 'messages': messages})
    if (len({row['id'] for row in rows}) != len(rows)
            or Counter(row['label'] for row in rows) != dict.fromkeys(LABELS, per_label)):
        raise ValueError(f'Unexpected ID or label distribution: {name}')
    return rows


def prepare(output: Path) -> None:
    def texts(rows):
        return [row['messages'][-1]['content'].split('\n\n用户文本：', 1)[1] for row in rows]

    train, dev = split_examples(examples('pool'))
    sets = {'train': train, 'dev': dev, 'regression': examples('regression'), 'challenge': examples('challenge')}
    for split, rows in sets.items():
        for other, reserved in sets.items():
            if split == other:
                continue
            index = DuplicateIndex(texts(reserved))
            if any(index.contains(text) for text in texts(rows)):
                raise ValueError(f'Text overlap: {split} vs {other}')

    output.mkdir(parents=True, exist_ok=True)
    destination = output / 'cuda_bundle'
    if destination.exists() or (output / 'local_eval').exists():
        raise FileExistsError('Choose an unused preparation directory')
    with TemporaryDirectory(dir=output) as temporary:
        workspace = Path(temporary)
        bundle = workspace / 'cuda_bundle'
        local = workspace / 'local_eval'
        training_data = bundle / 'data'
        training_data.mkdir(parents=True)
        local.mkdir()
        info = {}
        for split, rows in sets.items():
            folder = training_data if split in ('train', 'dev') else local
            path = folder / f'{split}.jsonl'
            write_jsonl(path, rows)
            info[split] = {'sha256': sha256(path), 'rows': len(rows), 'ids': [row['id'] for row in rows],
                           'counts': dict(Counter(row['label'] for row in rows))}
        manifest = {'schema': 1, 'base_revision': BASE_REVISION, 'seed': SEED,
                    'label_order': LABELS, 'synthetic': True, 'cross_split_near_overlaps': 0}
        write_json(training_data / 'manifest.json', {**manifest, 'splits': {k: info[k] for k in ('train', 'dev')},
                    'source_sha256': SOURCES['pool'][2]})
        write_json(local / 'manifest.json', {**manifest, 'splits': {k: info[k] for k in ('regression', 'challenge')},
                    'source_sha256': {k: SOURCES[k][2] for k in ('regression', 'challenge')}})
        pkg = bundle / 'experiments/solace_v3'
        pkg.mkdir(parents=True)
        for filename in ('__init__.py', 'classifier_assets.py', 'train_classifier.py'):
            shutil.copyfile(V3 / filename, pkg / filename)
        shutil.copyfile(V3 / 'requirements-classifier.lock', bundle / 'requirements.lock')
        shutil.copyfile(V3 / 'requirements-classifier-cu128.lock', bundle / 'requirements-cu128.lock')
        shutil.copyfile(V3 / 'CLASSIFIER_RUNBOOK.md', bundle / 'README.md')
        bundle.rename(destination)
        local.rename(output / 'local_eval')
    print(json.dumps({split: {k: v for k, v in summary.items() if k != 'ids'}
                      for split, summary in info.items()}, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    prepare(parser.parse_args().output)
