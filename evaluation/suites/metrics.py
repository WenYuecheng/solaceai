"""SolaceAI 评估指标计算与引用审计模块 (Evaluation Metrics & Citation Marker Audit)"""

from __future__ import annotations

import math
import re
from typing import Any



def retrieval_metrics(retrieved_ids: list[str | int], qrels: dict[str, int | float], top_k: int,
                      *, judgment_scope: str = 'closed_world') -> dict:
    """计算基于 Qrels 标注的相关性检索指标"""
    if top_k <= 0:
        raise ValueError('top_k must be positive')
    if judgment_scope not in {'closed_world', 'partial'}:
        raise ValueError('Unknown judgment scope')
    judgments = {str(key): float(value) for key, value in qrels.items()}
    if any(not math.isfinite(value) or value < 0 for value in judgments.values()):
        raise ValueError('qrels must be finite and nonnegative')
    gold = {key: value for key, value in judgments.items() if value > 0}
    returned = [str(key) for key in retrieved_ids[:top_k]]
    unknown = list(dict.fromkeys(key for key in returned if key not in judgments))
    coverage = {
        'judgmentScope': judgment_scope,
        'unjudgedIds': unknown if judgment_scope == 'partial' else [],
        'judgmentCoverage': (sum(key in judgments for key in returned) / len(returned)
                             if returned else 1.0) if judgment_scope == 'partial' else 1.0,
        'returnedCount': len(returned),
        'scoringStatus': 'incomplete_judgments' if judgment_scope == 'partial' and unknown else 'scored',
    }
    if judgment_scope == 'partial' and unknown:
        return {**coverage, **{key: None for key in
                ('recallAtK', 'precisionAtK', 'reciprocalRank', 'ndcgAtK', 'hit', 'firstRelevantRank')}}

    seen, gains, first = set(), [], 0
    for rank, key in enumerate(retrieved_ids[:top_k], 1):
        key = str(key)
        gain = gold.get(key, 0) if key not in seen else 0
        seen.add(key)
        gains.append(gain)
        if gain and not first:
            first = rank

    hits = sum(value > 0 for value in gains)
    dcg = sum((2 ** value - 1) / math.log2(rank + 2) for rank, value in enumerate(gains))
    ideal = sum((2 ** value - 1) / math.log2(rank + 2) for rank, value in enumerate(sorted(gold.values(), reverse=True)[:top_k]))

    return {
        **coverage,
        'recallAtK': hits / len(gold) if gold else 0.0,
        'precisionAtK': hits / top_k,
        'reciprocalRank': 1 / first if first else 0.0,
        'ndcgAtK': dcg / ideal if ideal else 0.0,
        'hit': bool(first),
        'firstRelevantRank': first,
    }


def classification_metrics(expected: list[str], predicted: list[str], labels: list[str]) -> dict:
    """计算多类别文本分类的全面评测指标"""
    if len(expected) != len(predicted) or any(value not in labels for value in expected):
        raise ValueError('Mismatched lengths or invalid reference label')

    per_class = {}
    matrix = {label: {value: 0 for value in [*labels, '__invalid__']} for label in labels}

    for truth, prediction in zip(expected, predicted):
        matrix[truth][prediction if prediction in labels else '__invalid__'] += 1

    for label in labels:
        tp = sum(a == label and b == label for a, b in zip(expected, predicted))
        fp = sum(a != label and b == label for a, b in zip(expected, predicted))
        fn = sum(a == label and b != label for a, b in zip(expected, predicted))
        precision = tp / max(1, tp + fp)
        recall = tp / max(1, tp + fn)
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        per_class[label] = {'precision': precision, 'recall': recall, 'f1': f1}

    return {
        'macroF1': sum(x['f1'] for x in per_class.values()) / max(1, len(labels)),
        'invalidOutputRate': sum(x not in labels for x in predicted) / max(1, len(predicted)),
        'perClass': per_class,
        'confusionMatrix': matrix,
    }


def aggregate_retrieval_metrics(rows: list[dict], keys: list[str]) -> dict:
    """聚合多条检索样本的评估指标，仅当所有查询均具备完整判定时计算均值。

    防止因部分样本数据缺失导致非客观的偏差发布；若样本存在未标注或无效值，均值返回 None 并提示缺失计数。

    Args:
        rows: 单样本检索指标字典列表。
        keys: 需统计均值的指标键名列表（如 recallAtK, ndcgAtK 等）。

    Returns:
        dict: 包含各项指标的总体均值 (means)、有效统计计数 (validCounts) 以及总样本量 (totalCases)。
    """
    means, counts = {}, {}
    for key in keys:
        values = [row[key] for row in rows if isinstance(row.get(key), (int, float))
                  and math.isfinite(row[key])]
        counts[key] = len(values)
        means[key] = sum(values) / len(values) if values and len(values) == len(rows) else None
    return {'means': means, 'validCounts': counts, 'totalCases': len(rows)}


def citation_marker_audit(answer: str, evidence: list[dict]) -> dict:
    """审计生成回复文本中的显式中括号引用标记，校验其是否严格归属于召回证据集"""
    allowed = {str(item['source']) for item in evidence if item.get('source')}
    allowed.update('chunk:' + str(item['chunk_id']) for item in evidence if item.get('chunk_id') is not None)
    allowed.update('chunk:' + str(item['chunk_uid']) for item in evidence if item.get('chunk_uid'))

    # 正则提取中括号内不超过 160 字符且不包含换行的引用文本
    markers = list(dict.fromkeys(re.findall(r'\[([^\[\]\n]{1,160})\]', answer)))
    unknown = [marker for marker in markers if marker not in allowed]

    return {
        'markers': markers,
        'unknownMarkers': unknown,
        'unknownMarkerCount': len(unknown),
        'factualCorrectnessVerified': False,
        'protocol': 'explicit_square_bracket_source_identity_v1',
    }


def metric_names(include_retrieval: bool = False) -> tuple[str, ...]:
    """获取标准 RAGAS 评测指标名称元组。

    Args:
        include_retrieval (bool): 是否包含检索阶段指标（context_precision, context_recall）。

    Returns:
        tuple[str, ...]: 评测指标名称集合。
    """
    generation = ('faithfulness', 'answer_relevancy')
    return generation + (('context_precision', 'context_recall') if include_retrieval else ())


def build_ragas_groups(llm: Any, embeddings: Any, include_retrieval: bool = False) -> list[Any]:
    """构建由轻量 RAGAS 框架驱动的评测指标实例列表。

    Args:
        llm: 实现了 BaseRagasLLM 接口的语言模型裁判适配器。
        embeddings: 实现了 BaseRagasEmbeddings 接口的向量嵌入适配器。
        include_retrieval (bool): 是否追加检索阶段指标计算对象。

    Returns:
        list[Any]: 已实例化的 Ragas Metric 指标评估对象列表。
    """
    from ragas.metrics import Faithfulness, AnswerRelevancy
    metrics = [
        Faithfulness(llm=llm, max_retries=1),
        AnswerRelevancy(llm=llm, embeddings=embeddings, strictness=3),
    ]
    if include_retrieval:
        from ragas.metrics import LLMContextPrecisionWithReference, LLMContextRecall
        metrics.extend([
            LLMContextPrecisionWithReference(llm=llm, max_retries=1),
            LLMContextRecall(llm=llm, max_retries=1),
        ])
    return metrics
