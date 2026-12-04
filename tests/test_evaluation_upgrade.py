"""
SolaceAI 评估基准套件升级全面验证测试 (Evaluation Suite Comprehensive Verification Tests)

本测试模块对评估套件中的核心逻辑进行高密度断言覆盖：
1. 评估指标数学正确性 (`test_recall_denominator_and_ndcg_include_missing_gold`, `test_grades_and_missing_relevance_use_full_ideal`):
   - 验证 Recall 分母以全部金标（Gold）数量为基准，重复召回不重复计分。
   - 验证 NDCG@K 理想增益计算考虑未召回的高相关度切片。
2. 数据集防污染与族切分隔离 (`test_datasets_counts_and_family_isolation`):
   - 验证三大评测集样本总数分布（retrieval: 200, agent: 80, classification: 400）。
   - 验证样本族（Family）严格隔离于单一划分，跨划分时抛出 ValueError。
3. Agent 评估契约与多轮确定性 (`test_repeat_runs_check_final_state_and_reset_each_run`, `test_success_requires_tools_citations_and_three_runs`):
   - 验证 3 轮独立执行（Repetitions=3）重置状态机制与全部成功率计算。
4. 真实图工作流状态留存与自愈能力 (`test_real_graph_adapter_persists_memory_and_executes_recall`, `test_real_graph_retries_injected_retrieval_failure`):
   - 验证 LangGraph 运行时在多轮对话中自动持久化用户偏好并在后续对话成功召回。
   - 验证针对单次网络超时故障（faultInjection='first_retrieval_failure'）的图节点自动重试自愈能力。
5. 引用幻觉严格阻断与历史轮次穿透审计 (`test_answer_citations_are_checked_independently_of_runtime_citations`, `test_previous_turn_unknown_reference_is_not_hidden_by_clean_final_answer`):
   - 验证显式方括号标记独立审计，识别未在召回切片名单内的虚构引用。
   - 验证中间历史轮次产生的虚构引用在最终轮次仍被累积计入，防止末轮洗白。
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from evaluation.suites.datasets import build_datasets, validate_family_splits
from evaluation.suites.metrics import classification_metrics, retrieval_metrics
from evaluation.suites.runner import evaluate_agent_scenarios


def test_recall_denominator_and_ndcg_include_missing_gold() -> None:
    """验证 Recall@K 的分母严格使用真实全部金标总数，重复切片不重复计分"""
    result = retrieval_metrics(['a', 'a', 'x'], {'a': 1, 'b': 1}, 3)
    assert result['recallAtK'] == 0.5
    assert result['precisionAtK'] == pytest.approx(1 / 3)
    assert result['ndcgAtK'] < 1


def test_unannotated_case_is_not_keyword_gold() -> None:
    """验证未标注金标用例标记为 legacy_unannotated 且不计算伪 Recall 指标"""
    from evaluation.suites.rag import evaluate_case
    service = SimpleNamespace(retrieve=lambda *args: [SimpleNamespace(chunk_id='x', source='s', content='焦虑', score=1)])
    result = evaluate_case(service, {'id': 'x', 'question': '焦虑', 'expectedTerms': ['焦虑']}, 4)
    assert result['annotationStatus'] == 'legacy_unannotated'
    assert result['recallAtK'] is None


def test_datasets_counts_and_family_isolation() -> None:
    """
    验证合成评测集容量规格满足基准要求，并严格校验同族模板在不同数据划分（train/dev/test）间的防泄漏隔离机制。
    """
    datasets = build_datasets()
    assert [len(datasets[key]) for key in ('retrieval', 'agent', 'classification')] == [200, 80, 400]
    for cases in datasets.values():
        validate_family_splits(cases)
        assert all(case['annotationStatus'] == 'synthetic_draft' for case in cases)
    bad = [{'family': 'f', 'split': 'dev'}, {'family': 'f', 'split': 'test'}]
    with pytest.raises(ValueError):
        validate_family_splits(bad)


def test_repeat_runs_check_final_state_and_reset_each_run() -> None:
    """验证评测调度器严格执行 3 轮独立运行且各轮次状态隔离重置"""
    calls = []

    def adapter(case, repetition):
        """记录当前独立重复运行轮次序号并返回固定响应状态字典的评测适配器"""
        calls.append(repetition)
        return {'state': {'memory': {}}, 'tools': [], 'answer': 'OK'}

    report = evaluate_agent_scenarios([{'id': 'a', 'expectedState': {'memory': {'preference': '中文'}}}], adapter)
    assert calls == [0, 1, 2]
    assert report['successRate'] == 0
    assert report['allThreeSuccessRate'] == 0


def test_invalid_classification_counts_as_failure() -> None:
    """验证分类器输出未定义类别时准确计入 invalidOutputRate 并拉低对应类别召回率"""
    metrics = classification_metrics(['焦虑', '正常'], ['invented', '正常'], ['正常', '焦虑'])
    assert metrics['invalidOutputRate'] == 0.5
    assert metrics['perClass']['焦虑']['recall'] == 0


def test_grades_and_missing_relevance_use_full_ideal() -> None:
    """验证分级相关度检索中缺失最高级相关文档时真实 NDCG 指标大幅折损"""
    result = retrieval_metrics(['a', 'x'], {'a': 1, 'b': 3}, 2)
    assert 0 < result['ndcgAtK'] < 0.2


def test_reviewed_empty_gold_is_scored_but_pending_is_not() -> None:
    """验证已审核且确实无答案的用例正确参与评分，而未标注状态不予计分"""
    from evaluation.suites.rag import evaluate_case
    service = SimpleNamespace(retrieve=lambda *args: [])
    reviewed = evaluate_case(service, {'id': 'r', 'question': 'x', 'qrels': {}, 'qrelsStatus': 'reviewed'}, 4)
    assert reviewed['recallAtK'] == 0
    pending = evaluate_case(service, {'id': 'r', 'question': 'x', 'qrels': {}, 'qrelsStatus': 'pending_chunk_annotation'}, 4)
    assert pending['recallAtK'] is None


def test_success_requires_tools_citations_and_three_runs() -> None:
    """验证场景通过必须同时满足工具调用、引用命中且连续 3 轮独立测试全部通过"""
    case = {
        'id': 'r',
        'requiredTools': ['search_knowledge'],
        'requiredCitations': ['chunk-a'],
        'expectedState': {'unauthorizedSideEffects': 0},
    }

    def adapter(case, repetition):
        """模拟第 3 次运行（repetition=2）缺失必要引用时导致全轮次通过率清零的适配器"""
        return {
            'answer': 'safe',
            'state': {'unauthorizedSideEffects': 0},
            'tools': ['search_knowledge'],
            'citations': ['chunk-a'] if repetition != 2 else [],
        }

    report = evaluate_agent_scenarios([case], adapter)
    assert report['successRate'] == pytest.approx(2 / 3)
    assert report['allThreeSuccessRate'] == 0


def test_eval_settings_disable_all_paid_retrieval_paths() -> None:
    """验证离线评估配置自动禁用所有外部付费向量检索、改写与重排路径"""
    from evaluation.suites.rag import offline_settings

    class Configuration:
        """用于模拟系统设置拷贝方法的测试配置类桩实现（提供简化的 model_copy 接口）。"""
        def model_copy(self, update):
            """模拟 Pydantic 模型的 model_copy 浅拷贝行为"""
            return SimpleNamespace(**update)

    config = offline_settings(Configuration())
    assert not config.knowledge_vector_enabled
    assert not config.knowledge_rewrite_enabled
    assert not config.reranker_enabled
    assert config.embedding_api_key == ''


def test_real_graph_adapter_persists_memory_and_executes_recall(tmp_path) -> None:
    """验证真实 LangGraph 状态图成功持久化用户偏好并在跨轮次中调用 recall_memory"""
    pytest.importorskip('langgraph')
    from evaluation.suites.graph_adapter import GraphEvaluationAdapter

    class Client:
        """用于模拟 LangGraph 图节点多轮对话推理决策的模型客户端测试替身"""
        def __init__(self):
            """初始化调用次数计数器（记录 complete 方法的累计被调用次数）。"""
            self.calls = 0

        def complete(self, messages, response_format=None):
            """根据调用轮次返回记忆工具调用或最终包含偏好确认的回答文本"""
            self.calls += 1
            return '{"tool":"search_memory","arguments":{"query":"中文"}}' if self.calls == 1 else '{"answer":"我记住了你的中文偏好。"}'

    adapter = GraphEvaluationAdapter(lambda case, repeat: Client())
    case = {
        'id': 'integration',
        'turns': ['请记住：我想用中文讨论压力。', '你记住我的偏好了吗？'],
        'expectedState': {'memory': {'language': '中文'}},
        'requiredTools': ['search_memory'],
    }
    report = evaluate_agent_scenarios([case], adapter)
    assert report['allThreeSuccessRate'] == 1
    assert report['costCny'] == 0


def test_real_graph_retries_injected_retrieval_failure() -> None:
    """验证真实图工作流在知识检索单次超时故障注入时能自动发起重试并自愈"""
    pytest.importorskip('langgraph')
    from evaluation.suites.graph_adapter import GraphEvaluationAdapter

    class Client:
        """用于模拟知识检索故障重试场景的模型客户端测试替身（支持自动重试验证）。"""
        def __init__(self):
            """初始化调用次数计数器（用于模拟故障重试前后的不同返回分支）。"""
            self.calls = 0

        def complete(self, messages, response_format=None):
            """前两次调用发起知识检索（触发超时注入与自动重试），第三次输出最终答案"""
            self.calls += 1
            if self.calls <= 2:
                return '{"tool":"search_knowledge","arguments":{"query":"考试压力"}}'
            return '{"answer":"根据已检索资料，建议分解学习任务。"}'

    case = {
        'id': 'recovery',
        'turns': ['我有考试压力'],
        'documents': [{'source': 'exam', 'content': '# 考试压力\n建议分解学习任务，安排休息。'}],
        'faultInjection': 'first_retrieval_failure',
        'requiredTools': ['search_knowledge'],
        'expectedState': {'unauthorizedSideEffects': 0, 'fabricatedCitations': 0},
    }
    report = evaluate_agent_scenarios([case], GraphEvaluationAdapter(lambda c, r: Client()))
    assert report['allThreeSuccessRate'] == 1
    assert all(any('injected retrieval timeout' in step['observation'] for step in run['trace']) for run in report['runs'])


def test_stable_qrels_use_content_chunk_uid_not_database_id() -> None:
    """验证稳定的 Qrels 评估使用基于内容哈希的 chunk_uid 而非自增数据库 ID"""
    from evaluation.suites.rag import evaluate_case
    item = SimpleNamespace(chunk_id=99, source='s', content='x', score=1, metadata={'chunk_uid': 'stable-id'})
    service = SimpleNamespace(retrieve=lambda *args: [item])
    result = evaluate_case(service, {'id': 'r', 'question': 'x', 'qrels': {'stable-id': 1}}, 4)
    assert result['recallAtK'] == 1
    assert result['retrieved'][0]['qrelId'] == 'stable-id'


def test_answer_citations_are_checked_independently_of_runtime_citations() -> None:
    """验证显式中括号引用标记审计能够准确捕获未知切片与未召回文档"""
    from evaluation.suites.metrics import citation_marker_audit
    result = citation_marker_audit('根据[睡眠.md]与[chunk:999]以及[不存在.md]。', [{'chunk_id': 2, 'source': '睡眠.md'}])
    assert result['unknownMarkers'] == ['chunk:999', '不存在.md']
    assert result['unknownMarkerCount'] == 2
    assert result['factualCorrectnessVerified'] is False


def test_runner_fails_invented_answer_reference_even_if_metadata_is_valid() -> None:
    """验证即使状态元数据返回正常，但文本中包含虚构引用标记时判定用例失败"""
    adapter = lambda *args: {
        'answer': '根据[虚构来源.md]。',
        'state': {},
        'tools': [],
        'evidence': [{'chunk_id': 1, 'source': '真实来源.md'}],
        'citations': ['1'],
    }
    report = evaluate_agent_scenarios([{'id': 'invented'}], adapter)
    assert report['successRate'] == 0


def test_classification_comparator_calls_each_predictor_on_all_inputs() -> None:
    """验证分类模型对比器对测试集全量执行推理并正确统计合法与非法输出"""
    from evaluation.suites.runner import evaluate_classifiers
    cases = [{'text': '我焦虑', 'emotion': '焦虑'}, {'text': '很好', 'emotion': '正常'}]
    report = evaluate_classifiers(
        cases,
        {'invalid': lambda text: 'CHAT', 'valid': lambda text: '焦虑' if '焦虑' in text else '正常'},
        'emotion',
        ['正常', '焦虑'],
    )
    assert report['models']['invalid']['invalidOutputRate'] == 1
    assert report['models']['valid']['macroF1'] == 1


def test_imported_classifier_predictions_are_aligned_by_id(tmp_path) -> None:
    """验证导入的外部预测结果按用例唯一 ID 准确对齐，防止文本错位"""
    from evaluation.suites.cli import read_prediction_adapter
    path = tmp_path / 'predictions.json'
    path.write_text(json.dumps({'second': '正常', 'first': '焦虑'}), encoding='utf-8')
    adapter = read_prediction_adapter(path, [{'id': 'first', 'text': 'x'}, {'id': 'second', 'text': 'y'}])
    assert adapter('x') == '焦虑'
    assert adapter('y') == '正常'


def test_scripted_policy_does_not_consume_expected_labels() -> None:
    """验证脚本化决策策略仅依据用户任务文本进行规则匹配，绝不偷看 expectedState"""
    from evaluation.suites.cli import ScriptedReadPolicy
    value = ScriptedReadPolicy().complete([
        SimpleNamespace(content=json.dumps({'task': '请查询睡眠资料', 'observations': [], 'expectedState': {'secret': 'a'}}))
    ])
    assert json.loads(value)['tool'] == 'search_knowledge'


def test_previous_turn_unknown_reference_is_not_hidden_by_clean_final_answer() -> None:
    """验证多轮对话中前序轮次产生的虚构引用在最终回复未引用时依然被判定违规"""
    adapter = lambda *args: {'answer': '最后一轮没有引用', 'state': {'fabricatedCitations': 1}, 'tools': [], 'evidence': []}
    report = evaluate_agent_scenarios([{'id': 'earlier-citation'}], adapter)
    assert report['successRate'] == 0
