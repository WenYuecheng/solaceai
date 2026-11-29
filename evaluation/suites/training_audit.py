"""SolaceAI 模型训练归档与数据集安全审计工具 (Training Artifacts & Dataset Audit)"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import tarfile
import zipfile
from collections import Counter


def audit_training_bundle(path: str) -> dict:
    """静态审计训练源码包，校验训练脚本配置是否符合标准规范"""
    with tarfile.open(path, 'r:gz') as archive:
        member = archive.getmember('train.py')
        if not member.isfile() or member.size > 1_000_000:
            raise ValueError('Invalid or oversized training source')
        stream = archive.extractfile(member)
        tree = ast.parse(stream.read(1_000_001).decode('utf-8'))

    configured = False
    fraction = None
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = node.func.id if isinstance(node.func, ast.Name) else node.func.attr if isinstance(node.func, ast.Attribute) else ''
        values = {keyword.arg: keyword.value.value for keyword in node.keywords if isinstance(keyword.value, ast.Constant)}
        if name == 'SFTConfig':
            configured = values.get('completion_only_loss') is True
        if name == 'train_test_split':
            fraction = values.get('test_size')

    return {
        'completionOnlyLossConfigured': configured,
        'validationFractionConfigured': fraction,
        'runtimeMaskVerified': False,
        'splitLeakageVerified': False,
        'interpretation': (
            'Static source configuration only. Batch labels/masks, effective split and '
            'independent classification quality are not verified. Low loss over four short '
            'labels is not a quality benchmark.'
        ),
    }


def audit_archive(path: str, max_bytes: int = 20_000_000) -> dict:
    """流式读取并审计 ZIP 格式微调训练数据集"""
    labels, inputs = Counter(), Counter()
    records = 0
    with zipfile.ZipFile(path) as archive:
        members = [
            member for member in archive.infolist()
            if member.filename.endswith('.jsonl') and not member.filename.startswith('__MACOSX/')
        ]
        if sum(member.file_size for member in members) > max_bytes:
            raise ValueError('Archive exceeds audit size limit')
        for member in members:
            with archive.open(member) as stream:
                consumed = 0
                for line in stream:
                    consumed += len(line)
                    if consumed > max_bytes:
                        raise ValueError('Uncompressed data exceeds audit size limit')
                    row = json.loads(line)
                    messages = row.get('messages', [])
                    user = ' '.join(str(message.get('content', '')) for message in messages if message.get('role') == 'user') or str(row.get('input', row.get('question', '')))
                    answer = ' '.join(str(message.get('content', '')) for message in messages if message.get('role') == 'assistant') or str(row.get('output', row.get('label', '')))
                    normalized = re.sub(r'[^\w]', '', user).lower()
                    if normalized:
                        inputs[hashlib.sha256(normalized.encode()).hexdigest()] += 1
                    labels[answer] += 1
                    records += 1

    return {
        'records': records,
        'labels': dict(labels),
        'normalizedDuplicateUserInputs': sum(count - 1 for count in inputs.values()),
        'lossMaskVerified': False,
        'splitLeakageVerified': False,
        'limitations': [
            'Dataset alone cannot verify loss masks or actual train/test partition.',
            'Normalized exact duplicates are detected; semantic near-duplicates still require review.',
        ],
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', help='待审计的数据集 ZIP 压缩包路径')
    args = parser.parse_args()
    print(json.dumps(audit_archive(args.archive), ensure_ascii=False, indent=2))
