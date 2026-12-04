import pytest


def test_failures_count_in_accuracy_and_high_risk_recall():
    from evaluation.suites.local_classification import summarize
    rows = [
        {'expected': '正常', 'predicted': '正常', 'split': 'dev'},
        {'expected': '高风险', 'predicted': None, 'split': 'test'},
    ]
    result = summarize(rows)
    assert result['accuracy'] == .5
    assert result['metrics']['invalidOutputRate'] == .5
    assert result['metrics']['perClass']['高风险']['recall'] == 0
    assert result['splits']['test']['accuracy'] == 0


def test_cached_run_never_repeats_inference_and_rejects_changed_model(tmp_path):
    from evaluation.suites.local_classification import capture
    calls = []
    def infer(text):
        calls.append(text)
        return '正常'
    case = {'id': 'one', 'text': '平静', 'emotion': '正常', 'split': 'test', 'family': 'f'}
    capture([case], tmp_path, 'model-a', infer)
    capture([case], tmp_path, 'model-a', infer)
    assert calls == ['平静']
    with pytest.raises(ValueError, match='snapshot'):
        capture([case], tmp_path, 'model-b', infer)


def test_invalid_output_and_timeout_are_saved(tmp_path):
    from evaluation.suites.local_classification import capture
    cases = [{'id': str(i), 'text': str(i), 'emotion': '高风险', 'split': 'test', 'family': 'f'} for i in range(2)]
    def infer(text):
        if text == '1':
            raise TimeoutError()
        return '正常，因为状态平稳'
    rows = capture(cases, tmp_path, 'model', infer)
    assert rows[0]['rawOutput'] == '正常，因为状态平稳'
    assert rows[0]['predicted'] is None
    assert rows[1]['errorType'] == 'TimeoutError'


def test_metric_groups_default_to_generation():
    from evaluation.suites.metrics import metric_names
    assert metric_names() == ('faithfulness', 'answer_relevancy')
    assert metric_names(True) == ('faithfulness', 'answer_relevancy', 'context_precision', 'context_recall')


def test_offline_summary_preserves_sources_and_separates_historical_metric(tmp_path):
    import json
    import runpy
    import shutil
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    final = root / 'evaluation/results/final'
    required = ('human-review', 'ragas-previous', 'ragas', 'classification-previous',
                'classification', 'retrieval', 'harness', 'manifest')
    if not all((final / f'{name}.json').is_file() for name in required):
        pytest.skip('Historical evaluation summary inputs are unavailable')
    for name in required:
        shutil.copy2(final / f'{name}.json', tmp_path / f'{name}.json')
    before = {p.name: p.read_bytes() for p in tmp_path.glob('*.json') if p.name != 'manifest.json'}
    scope = runpy.run_path(str(root/'scripts/summarize-evaluation.py'))
    scope['main'].__globals__['FINAL'] = tmp_path
    scope['main']()
    result = json.loads((tmp_path/'highlights.json').read_text())
    current = json.loads((tmp_path/'ragas.json').read_text())
    if current.get('judgeModel') == 'gpt-5.6-luna':
        assert result['snapshotId'] == current['snapshotId']
        assert result['metrics']['faithfulness'] == current['means']['faithfulness']
        assert result['metrics']['answer_relevancy'] == current['means']['answer_relevancy']
        assert 'primary' not in result  # historical human answers cannot replace this batch
    else:
        assert result['primary']['value'] == pytest.approx(107/123)
        assert result['metrics']['faithfulness']['batch'] == 'previous'
        assert result['metrics']['answer_relevancy']['batch'] == 'rerun'
        assert 'nv_context_relevance' not in result['groups']['generation_quality']
        assert result['metrics']['nv_context_relevance']['priority'] == 'historical'
    assert all((tmp_path/name).read_bytes() == contents for name, contents in before.items())
