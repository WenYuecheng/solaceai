"""
SolaceAI 开发集检索基准离线评测单元测试 (Development Retrieval Benchmark Unit Tests)

本测试模块验证基于开发集语料与人工精确标注引用（Qrels）的检索比对流水线：
1. 真实语料离线零网络执行验证 (`test_source_annotations_resolve_and_run_offline`):
   - 验证评测运行过程中全面拦截 `httpx.post` 与套接字连接（`socket.connect`），确认零网络开销与零外部 API 调用 (`apiCalls=0`)。
   - 验证检索对比系统覆盖基准 BM25 与倒数排名融合降级系统 (`rrf_lexical_fallback`)。
   - 验证评测结果的确定性与可重复性（相同输入多次运行结果完全一致）。
2. 证据引用变更或模糊二义性安全闭锁 (`test_changed_or_ambiguous_evidence_fails_closed`):
   - 验证当标注的引用文本片段不存在于源文件中时，立即抛出明确异常。
   - 验证当标注的引用文本片段在源文件中多次重复出现导致二义性无法唯一定位切片时，严格闭锁报错。
3. 冻结 Qrels 快照漂移防护 (`test_frozen_qrels_reject_identity_drift`):
   - 验证在语料切片哈希或 Qrels 发生漂移时，系统拒绝未授权变更，防止基准评测标准失真。
"""

from __future__ import annotations

import copy
import unittest
from pathlib import Path
from unittest.mock import patch


@unittest.skipUnless(
    (Path(__file__).resolve().parents[1] / 'archive/quality-upgrade/app/knowledge').is_dir(),
    'Historical development retrieval corpus is unavailable',
)
class DevelopmentEvaluationTests(unittest.TestCase):
    """
    开发集检索离线基准评测、黄金标注对齐与网络隔离单元测试套件

    验证样本集引用解析、零 API 调用网络沙箱隔离及确定性重现基线指标。
    """

    def test_source_annotations_resolve_and_run_offline(self) -> None:
        """验证标注引用能够正确解析为切片且整个评测过程绝对离线不发起网络调用"""
        from evaluation.suites.development import load_cases, run_development
        cases = load_cases()
        self.assertGreaterEqual(len(cases['retrieval']), 25)
        with patch('httpx.post', side_effect=AssertionError('Network forbidden')), patch('socket.socket.connect', side_effect=AssertionError('Network forbidden')):
            report = run_development(cases)
        self.assertFalse(report['provenance']['expertReviewed'])
        self.assertEqual(report['apiCalls'], 0)
        self.assertEqual(set(report['systems']), {'bm25', 'rrf_lexical_fallback'})
        self.assertGreater(report['noAnswer']['count'], 0)
        self.assertTrue(all(row['qrels'] for row in report['queries']))
        self.assertEqual(report['corpusDocuments'], 11)
        self.assertTrue(all(len(row['qrels']) == 1 for row in report['queries']))
        self.assertEqual(report['systems'], run_development(cases)['systems'])
        self.assertEqual(report['noAnswer']['count'], len(report['noAnswer']['cases']))

    def test_changed_or_ambiguous_evidence_fails_closed(self) -> None:
        """验证不存在的引用片段或产生多切片歧义的高频词触发安全闭锁报错"""
        from evaluation.suites.development import load_cases, run_development
        cases = copy.deepcopy(load_cases())
        cases['retrieval'][0]['expectedEvidence'][0]['quote'] = 'THIS SPAN IS NOT IN THE SOURCE'
        with self.assertRaisesRegex(ValueError, 'Evidence'):
            run_development(cases)
        cases = copy.deepcopy(load_cases())
        cases['retrieval'][0]['expectedEvidence'][0]['quote'] = '学生'
        with self.assertRaisesRegex(ValueError, 'Evidence'):
            run_development(cases)

    def test_frozen_qrels_reject_identity_drift(self) -> None:
        """验证冻结的 Qrels 数据集出现哈希或身份漂移时拒绝运行"""
        from evaluation.suites.development import load_cases, run_development
        with self.assertRaisesRegex(ValueError, 'Frozen qrels'):
            run_development(load_cases(), frozen_qrels={})
