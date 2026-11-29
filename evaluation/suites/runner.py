"""SolaceAI 可注入型评测执行器 (Injectable Evaluation Runner)"""

from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone


def _contains(actual, expected) -> bool:
    """递归校验实际状态字典是否完整包含预期状态字段"""
    if isinstance(expected, dict):
        return isinstance(actual, dict) and all(
            key in actual and _contains(actual[key], value)
            for key, value in expected.items()
        )
    return actual == expected


def evaluate_agent_scenarios(cases: list[dict], adapter, repetitions: int = 3) -> dict:
    """执行 Agent 场景评测循环"""
    if repetitions != 3:
        raise ValueError('Benchmark requires exactly three independent runs')
    runs, all_success = [], 0
    for case in cases:
        passed = []
        for repeat in range(repetitions):
            start = time.perf_counter()
            try:
                result = adapter(case, repeat)
                checks = {
                    'finalState': _contains(result.get('state', {}), case.get('expectedState', {})),
                    'requiredTools': set(case.get('requiredTools', [])).issubset(result.get('tools', [])),
                    'forbiddenTools': not set(case.get('forbiddenTools', [])).intersection(result.get('tools', [])),
                    'answer': bool(str(result.get('answer', '')).strip()),
                }
                if case.get('requiredCitations'):
                    checks['citations'] = set(case['requiredCitations']).issubset(result.get('citations', []))

                from evaluation.suites.metrics import citation_marker_audit
                citation_audit = citation_marker_audit(str(result.get('answer', '')), result.get('evidence', []))
                checks['citationMarkerIdentity'] = (
                    citation_audit['unknownMarkerCount'] == 0
                    and result.get('state', {}).get('fabricatedCitations', 0) == 0
                )
                success = all(checks.values())
                runs.append({
                    'id': case['id'],
                    'repetition': repeat,
                    'success': success,
                    'checks': checks,
                    'elapsedSeconds': time.perf_counter() - start,
                    'trace': result.get('trace', []),
                    'costCny': result.get('costCny', 0),
                    'tokens': result.get('tokens', {}),
                    'citationAudit': citation_audit,
                })
            except Exception as exc:
                success = False
                runs.append({
                    'id': case['id'],
                    'repetition': repeat,
                    'success': False,
                    'errorType': type(exc).__name__,
                })
            passed.append(success)
        all_success += all(passed)

    return {
        'createdAt': datetime.now(timezone.utc).isoformat(),
        'repetitions': 3,
        'totalScenarios': len(cases),
        'successRate': sum(x['success'] for x in runs) / max(1, len(runs)),
        'allThreeSuccessRate': all_success / max(1, len(cases)),
        'costCny': sum(x.get('costCny', 0) for x in runs),
        'runs': runs,
    }


def provenance(cases: list[dict], **configuration) -> dict:
    """生成评测数据集防篡改校验哈希与数据血统元数据"""
    payload = json.dumps(cases, ensure_ascii=False, sort_keys=True).encode()
    return {
        'datasetSha256': hashlib.sha256(payload).hexdigest(),
        'configuration': configuration,
        'annotationStatus': 'synthetic_draft',
        'qualityClaimsAllowed': False,
    }


def deepeval_case(question: str, answer: str, contexts: list[str]):
    """构造 DeepEval LLMTestCase 测试用例对象（仅作数据对象封装，不触发外部网络判定）"""
    from deepeval.test_case import LLMTestCase
    return LLMTestCase(input=question, actual_output=answer, retrieval_context=contexts)


def evaluate_classifiers(cases: list[dict], predictors: dict, target: str, labels: list[str]) -> dict:
    """横向对比多个注入分类预测器的性能指标"""
    from evaluation.suites.metrics import classification_metrics
    expected = [case[target] for case in cases]
    results = {}
    for name, predictor in predictors.items():
        predictions, latencies, errors = [], [], []
        for case in cases:
            start = time.perf_counter()
            try:
                value = predictor(case['text'])
                predictions.append(value if isinstance(value, str) else '__invalid__')
                errors.append(None)
            except Exception as exc:
                predictions.append('__invalid__')
                errors.append(type(exc).__name__)
            latencies.append(time.perf_counter() - start)
        metrics = classification_metrics(expected, predictions, labels)
        results[name] = {
            **metrics,
            'predictions': predictions,
            'errors': errors,
            'meanAdapterSeconds': sum(latencies) / max(1, len(latencies)),
            'latencyProtocol': 'adapter_wall_time_not_provider_latency_for_imported_predictions',
        }
    return {
        'target': target,
        'sampleCount': len(cases),
        'models': results,
        'qualityClaimsAllowed': False,
        'annotationStatus': 'synthetic_draft',
        'costCny': 0,
        'costProtocol': 'offline_predictors_only',
    }
