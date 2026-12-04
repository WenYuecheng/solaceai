import json
from pathlib import Path

import httpx
import pytest

from evaluation.suites.independent_judge import IndependentJudge, JudgeBudgetExceeded
from evaluation.suites.reviewed_run import ANNOTATION, uid_mapping, pilot_cases, dataset
from app.services.chunking import structural_chunks
from types import SimpleNamespace


def judge(tmp_path, limit=1):
    private=tmp_path/'private.json'
    private.write_text(json.dumps({'base_url':'https://www.cun.ai/v1','api_key':'test-not-a-secret'}))
    return IndependentJudge(tmp_path,'snapshot',limit,private)


def response(raw='{"ok":true}', finish='stop'):
    return httpx.Response(200,request=httpx.Request('POST','https://www.cun.ai/v1/chat/completions'),
        json={'usage':{'prompt_tokens':100,'completion_tokens':100},
              'choices':[{'finish_reason':finish,'message':{'content':raw}}]})


def test_caches_output_and_accounts_only_once(tmp_path, monkeypatch):
    calls=[]
    monkeypatch.setattr(httpx,'post',lambda *args,**kw: (calls.append(kw) or response()))
    client=judge(tmp_path)
    assert client.ask('prompt')==client.ask('prompt')=='{"ok":true}'
    assert len(calls)==1 and client.totals()['calls']==1
    assert 'test-not-a-secret' not in (tmp_path/'judge-costs.sqlite').read_bytes().decode('latin1')


def test_reservation_blocks_call_before_network(tmp_path,monkeypatch):
    monkeypatch.setattr(httpx,'post',lambda *args,**kw: pytest.fail('Must not request'))
    with pytest.raises(JudgeBudgetExceeded):judge(tmp_path,0).ask('prompt')


def test_incomplete_response_retries_at_most_once_and_preserves_cost(tmp_path,monkeypatch):
    calls=[]
    monkeypatch.setattr(httpx,'post',lambda *args,**kw: (calls.append(kw) or response('{', 'length')))
    client=judge(tmp_path)
    with pytest.raises(RuntimeError):client.ask('prompt')
    assert len(calls)==2 and client.totals()['estimatedUsd']>0
    assert len(list((tmp_path/'judge-calls').glob('*.json')))==2


@pytest.mark.skipif(not ANNOTATION.is_file(), reason='Historical annotation fixture is unavailable')
def test_frozen_mapping_is_bijective_and_rejects_text_change():
    labels,corpus=dataset();rows=[]
    for path in sorted(Path('packages/core/app/knowledge').glob('*.md')):
        for i,chunk in enumerate(structural_chunks(path.read_text(),path.name,300,40,1200)):
            rows.append(SimpleNamespace(id=len(rows)+1,source=path.name,source_index=i,content=chunk.content))
    assert len(uid_mapping(rows,corpus))==423
    rows[0].content='变更后的正文'
    with pytest.raises(ValueError):uid_mapping(rows,corpus)
    assert len({c['targetSource'] for c in pilot_cases(labels['cases'])})==10
