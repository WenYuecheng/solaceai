from types import SimpleNamespace
import pytest
from evaluation.suites import quality_suite
from evaluation.suites.rag import evaluate_case


def test_budget_covers_every_source_exactly():
    counts = quality_suite.document_budget([f'{i:02}.md' for i in range(53)], 120)
    assert sum(counts.values()) == 120
    assert set(counts.values()) == {2, 3}
    with pytest.raises(ValueError):
        quality_suite.document_budget(['a', 'b'], 1)


def test_saved_evidence_does_not_retrieve_again():
    def forbidden(*args):
        pytest.fail('retrieval repeated')
    service = SimpleNamespace(retrieve=forbidden)
    evidence = [SimpleNamespace(chunk_id=1, source='a', content='x', score=1, metadata={'chunk_uid': 'uid'})]
    result = evaluate_case(service, {'id': 'x', 'question': 'x', 'qrels': {'uid': 2}}, 4, retrieved=evidence)
    assert result['recallAtK'] == 1


def test_format_repair_cannot_change_question():
    original = [{'question': 'original', 'reference': 'reference'}]
    with pytest.raises(ValueError):
        quality_suite.validate_generated([{'question': 'changed', 'reference': 'reference', 'qrels': {'c001': 2}}], 1, {'c001'}, original)


def test_overproduced_questions_are_preserved_only_after_format_repair():
    rows = [{'question': f'q{i}', 'reference': 'r', 'qrels': {'c001': 2}} for i in range(7)]
    with pytest.raises(ValueError):
        quality_suite.validate_generated(rows, 4, {'c001'})
    assert quality_suite.validate_generated(rows, 4, {'c001'}, rows, allow_overproduction=True) == rows


def test_audited_retrieval_keeps_degradation_and_never_calls_plain_retrieve():
    calls = []
    service = SimpleNamespace(retrieve=lambda *a: pytest.fail('plain retrieve hides diagnostics'),
        retrieve_request=lambda request: calls.append(request.query) or SimpleNamespace(
            evidence=['evidence'], to_dict=lambda: {'degradation_reasons': ['milvus_bge_failed:TimeoutError'],
            'rerank_method': 'semantic_local_cross_encoder', 'rankings': {}, 'queries': ['q']}))
    evidence, pipeline = quality_suite.retrieve_once(service, 'q', 'milvus_bge', 4)
    assert calls == ['q']
    assert evidence == ['evidence']
    assert pipeline['degradation_reasons'] == ['milvus_bge_failed:TimeoutError']
