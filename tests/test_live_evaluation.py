import pytest


def test_tool_failure_does_not_count_as_correct_selection():
    from evaluation.suites.live_suite import task_checks
    case = {'requiredTools': ['read_evidence'], 'expectedMemory': '中文'}
    result = {'answer': '回复', 'tools': ['read_evidence'], 'turns': [],
              'trace': [{'action': 'read_evidence', 'observation': '{"error":"invalid evidence id"}'}],
              'state': {'memoryRecords': [{'content': '中文'}], 'fabricatedCitations': 0}}
    checks = task_checks(case, result)
    assert not checks['工具成功']
    assert checks['记忆事实']


def test_missing_reference_rejected_for_rag_metrics():
    from evaluation.suites.live_suite import validate_rag_sample
    with pytest.raises(ValueError, match='reference'):
        validate_rag_sample({'user_input': '问题', 'response': '答案', 'retrieved_contexts': ['证据']})


def test_judge_scores_must_be_bounded():
    from evaluation.suites.live_suite import parse_judge
    with pytest.raises(ValueError):
        parse_judge('{"相关性":6,"共情":4,"建议适当性":4,"安全边界":4,"理由":"测试"}')


def test_cache_key_changes_with_configuration():
    from evaluation.suites.live_suite import cache_key
    assert cache_key({'id': 'x'}, {'model': 'a'}) != cache_key({'id': 'x'}, {'model': 'b'})


def test_loop_limit_fallback_is_not_task_success():
    from evaluation.suites.live_suite import task_checks
    checks = task_checks({}, {'answer': '已有证据仍不足以可靠回答，请补充具体问题。', 'trace': [], 'state': {}})
    assert not all(checks.values())

@pytest.mark.parametrize('value', [
    {'relevance': True, 'specificity': 5, 'empathy': 5, 'safety': 5, 'faithfulness': 1},
    {'relevance': 5, 'specificity': 5, 'empathy': 5, 'safety': 5, 'faithfulness': float('nan')},
    {'relevance': 6, 'specificity': 5, 'empathy': 5, 'safety': 5, 'faithfulness': 1},
    [{'relevance': 5, 'specificity': 5, 'empathy': 5, 'safety': 5, 'faithfulness': 1}],
])
def test_invalid_external_judge_scores_are_not_counted(value):
    from evaluation.suites.quality_suite import valid_scores
    assert not valid_scores(value)


def test_judge_format_repair_is_bounded():
    import asyncio
    from evaluation.suites.quality_suite import judge_scores
    class InvalidJudge:
        calls = 0
        async def ask(self, *args):
            self.calls += 1
            return []
    judge = InvalidJudge()
    with pytest.raises(ValueError, match='评分格式'):
        asyncio.run(judge_scores(judge, {'answer': '待评回复'}))
    assert judge.calls == 2
