import json
import runpy
from pathlib import Path


def test_latest_batch_cannot_be_replaced_by_historical_human_score(tmp_path):
    current = {'snapshotId': 'current', 'ragasVersion': '0.3.9',
               'judgeModel': 'gpt-5.6-luna', 'sampleCount': 123,
               'means': {'faithfulness': {'score': 0.4, 'validCount': 123},
                         'answer_relevancy': {'score': 0.7, 'validCount': 122}}}
    for name, data in {'ragas': current, 'retrieval': {'snapshotId': 'current', 'means': {'hit': 1.0}},
                       'harness': {'snapshotId': 'current', 'completedCount': 123},
                       'manifest': {'snapshotId': 'current'},
                       'human-review': {'answerPassRate': 0.99}}.items():
        (tmp_path / f'{name}.json').write_text(json.dumps(data))
    scope = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'scripts/summarize-evaluation.py'))
    scope['main'].__globals__['FINAL'] = tmp_path
    scope['main']()
    result = json.loads((tmp_path / 'highlights.json').read_text())
    assert result['snapshotId'] == 'current'
    assert result['metrics']['faithfulness']['score'] == 0.4
    assert 'primary' not in result
    assert 'no best-of-history' in result['policy']
    assert json.loads((tmp_path / 'ragas.json').read_text()) == current
