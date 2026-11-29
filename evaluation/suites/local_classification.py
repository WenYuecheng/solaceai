"""基于现有合成用例的可断点续跑纯本地情绪分类评测工具 (Resumeable Local Emotion Evaluation).

本模块针对本地部署的微调 Qwen 情绪分类模型，执行隔离的离线推理与准确率统计：
1. 纯本地离线执行：严格断开云端凭据与外部网络，仅与本地 127.0.0.1:11434 Ollama 交互；
2. 断点续跑与快照对齐：依据样本 ID 与快照指纹持久化单条结果，中途退出可无缝恢复；
3. 统计度量：计算 Macro F1、准确率、混淆矩阵以及开发集 (dev) 与测试集 (test) 的族切分表现。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

from evaluation.suites.metrics import classification_metrics
from evaluation.suites.snapshot import read_record, write_record, file_hash
from apps.offline.emotion_classifier import LABELS, EmotionClassifier, LocalEmotionClient

ROOT = Path(__file__).resolve().parents[2]


def summarize(rows: list[dict]) -> dict:
    """汇总全量评测样本及各切分数据集（dev/test）的准确率与分类指标。

    Args:
        rows: 包含真实标签 (expected) 与模型预测 (predicted) 的结果字典列表。

    Returns:
        dict: 聚合准确率、Macro F1 以及各分集指标的统计报告字典。
    """
    def aggregate(items):
        expected = [r['expected'] for r in items]
        predicted = [r['predicted'] or '__invalid__' for r in items]
        return {'count': len(items),
                'accuracy': sum(a == b for a, b in zip(expected, predicted)) / len(items) if items else None,
                'metrics': classification_metrics(expected, predicted, list(LABELS))}
    return {**aggregate(rows), 'splits': {
        split: aggregate([r for r in rows if r['split'] == split]) for split in ('dev', 'test')}}


def capture(cases, output, snapshot_id, infer):
    """批量执行情绪分类评测样本推理并持久化单条运行记录。

    针对评测集中的每一条样本，先检查本地缓存中是否存在对应 snapshotId 的评测记录，
    若不存在则调用 infer 函数进行模型预测并记录耗时、原始模型输出与预测标签。

    Args:
        cases (list[dict]): 待评测的分类样本列表。
        output (Path): 评测结果输出目录。
        snapshot_id (str): 当前运行批次的唯一快照 ID。
        infer (Callable): 封装了模型调用的推理函数。

    Returns:
        list[dict]: 包含各条用例预测结果及性能指标的完整数据行列表。

    Raises:
        ValueError: 当用例 ID 存在重复或包含非法字符时抛出。
    """
    if len({c['id'] for c in cases}) != len(cases):
        raise ValueError('Duplicate case IDs')
    rows = []
    for case in cases:
        if not re.fullmatch(r'[A-Za-z0-9_-]+', case['id']):
            raise ValueError('Unsafe case ID')
        path = output / (case['id'] + '.json')
        row = read_record(path, snapshot_id)
        if row is None:
            start = time.perf_counter()
            row = {'snapshotId': snapshot_id, 'id': case['id'], 'family': case['family'],
                   'split': case['split'], 'expected': case['emotion'], 'predicted': None,
                   'rawOutput': None, 'errorType': None}
            try:
                row['rawOutput'] = infer(case['text'])
                label = row['rawOutput'].strip()
                if label not in LABELS:
                    raise ValueError('Invalid emotion output')
                row['predicted'] = label
            except Exception as exc:
                row['errorType'] = type(exc).__name__
            row['elapsedMs'] = (time.perf_counter() - start) * 1000
            write_record(path, row)
        rows.append(row)
        if len(rows) % 20 == 0:
            print(f'local emotion {len(rows)}/{len(cases)}', flush=True)
    return rows


def main():
    """本地微调情绪分类模型评测主入口。

    执行流程：
    1. 解析命令行参数（评测集路径、输出结果路径）；
    2. 连接本地 Ollama 服务端点并校验微调模型 Digest 签名，严禁继承云端环境变量；
    3. 校验评测集完整性（400 条用例及标签范围）；
    4. 提取真实生产 Prompt 模板并生成确定性快照 SHA-256；
    5. 执行评测打分、汇总 Precision/Recall/F1 并将结果持久化写入磁盘。
    """
    from app.core.config import Settings
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=ROOT/'evaluation/data/drafts/classification.json')
    parser.add_argument('--output', type=Path, default=ROOT/'evaluation/results/final/local-classification.json')
    args = parser.parse_args()
    # 严禁从 .env 继承云端凭证或远程 Ollama 服务端点，确保纯离线评测
    settings = Settings(_env_file=None, ai_provider='ollama', paid_api_enabled=False,
                        ollama_base_url='http://127.0.0.1:11434',
                        finetuned_model_name='solaceai-qwen2.5-7b-ft:latest')
    with httpx.Client(base_url=settings.ollama_base_url, trust_env=False, timeout=10) as client:
        response = client.get('/api/tags'); response.raise_for_status()
        model = next(m for m in response.json()['models'] if m['name'] == settings.finetuned_model_name)
    cases = json.loads(args.dataset.read_text())
    if len(cases) != 400 or any(c['emotion'] not in LABELS for c in cases):
        raise ValueError('Expected the existing 400-case emotion dataset')
    class RawClient(LocalEmotionClient):
        def complete(self, messages):
            self.messages = [m.model_dump() for m in messages]
            self.raw = super().complete(messages)
            return self.raw
    client = RawClient(settings)
    classifier = EmotionClassifier(client)
    def infer(text):
        # 复用生产环境 Prompt 与清洗器，同时保留模型原始未清洗输出以便排查
        client.raw = None
        try:
            classifier.classify(text)
        except ValueError:
            if client.raw is None:
                raise
        return client.raw
    # 通过生产分类器拦截并捕获真实 Prompt 模板，不触发真实模型推理
    class PromptCapture:
        def complete(self, messages):
            self.messages = [m.model_dump() for m in messages]
            return '正常'
    prompt = PromptCapture(); EmotionClassifier(prompt).classify('__TEXT__')
    identity = {'datasetSha256': file_hash(args.dataset), 'model': model['name'], 'modelDigest': model['digest'],
                'promptSha256': hashlib.sha256(json.dumps(prompt.messages, ensure_ascii=False).encode()).hexdigest(),
                'sourceHashes': {p.name: file_hash(p) for p in [Path(__file__), ROOT/'apps/offline/emotion_classifier.py', ROOT/'packages/core/app/services/privacy.py']},
                'temperature': 0, 'numPredict': 16, 'endpoint': settings.ollama_base_url}
    sid = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    rows = capture(cases, args.output.parent/'local-classification-runs', sid, infer)
    def normalize(text): return re.sub(r'[^\w]', '', text).lower()
    training = [json.loads(line) for line in (ROOT/'models/psychqa_synthetic.jsonl').read_text().splitlines() if line.strip()]
    inputs = {normalize(r['input']) for r in training}
    report = {'createdAt': datetime.now(timezone.utc).isoformat(), 'snapshotId': sid, **identity,
              **summarize(rows), 'results': rows, 'externalApiRequests': 0,
              'normalizedExactTrainingOverlap': sum(normalize(c['text']) in inputs for c in cases),
              'semanticNearDuplicateAuditCompleted': False, 'adapterToGgufProvenanceVerified': False,
              'scope': 'Existing synthetic development emotion labels, not human gold; no base-model comparison. Training loss is separate. Runtime GGUF-to-training Adapter linkage not fully verified.'}
    write_record(args.output, report)
    print(json.dumps({k: report[k] for k in ('count', 'accuracy', 'splits', 'externalApiRequests')}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
