import json
from types import SimpleNamespace
from contextlib import contextmanager
from app.services.answer_trace import project_step
from app.services.knowledge import SearchResult
from app.services.retrieval import RetrievalRequest, retrieve_upgraded


def test_detail_projection_is_offline_only_and_bounded():
    step = dict(stage='rerank', status='completed', retrievalDetails=[dict(channel='rerank', queryIndex=1, method='semantic_local_cross_encoder', total=1, candidates=[dict(rank=1, chunkId=1, source='guide', content='help', score=.8, secret='hidden')])])
    assert 'retrievalDetails' not in project_step(step)
    projected = project_step(step, allow_details=True)
    assert projected['retrievalDetails'][0]['candidates'][0] == dict(rank=1, chunkId=1, source='guide', content='help', score=.8)
    assert 'hidden' not in json.dumps(projected)


def test_offline_records_actual_scores_at_each_stage(monkeypatch):
    import app.core.backends as backends
    a = SearchResult(1, 'a', '焦虑缓解', .9)
    b = SearchResult(2, 'b', '睡眠改善', .5)
    class Engine:
        def get_recall_lanes(self, *args):
            return {'dense':[a,b], 'sparse':[b], 'milvus_fused':[SearchResult(2,'b','睡眠改善',.03), SearchResult(1,'a','焦虑缓解',.02)]}, {'milvus_fused'}, True
    monkeypatch.setattr(backends, 'knowledge_backend', lambda s: SimpleNamespace(retrieval_engine=lambda s: Engine()))
    class Recorder:
        def __init__(self): self.events=[]
        @contextmanager
        def stage(self, name):
            info={};yield info;self.events.append((name,info))
    class Service:
        settings=SimpleNamespace(runtime_profile='offline',knowledge_backend='milvus_bge')
        public_trace=Recorder()
        def _all_chunks(self): return []
        def _evidence_metadata(self,item): return {}
    class Reranker:
        method='semantic_local_cross_encoder'
        def rerank(self,q,texts):return [(0,.1),(1,.8)]
    s=Service(); retrieve_upgraded(s, RetrievalRequest('焦虑'), reranker=Reranker())
    events=dict(s.public_trace.events)
    lanes=events['recall']['retrievalDetails']
    assert [(r['channel'],r['total']) for r in lanes]==[('dense',2),('sparse',1),('milvus_rrf',2)]
    assert lanes[0]['candidates'][0]['score']==.9
    assert lanes[2]['candidates'][0]['score']==.03
    assert events['rerank']['retrievalDetails'][0]['candidates'][0]['chunkId']==1
    assert events['rerank']['retrievalDetails'][0]['candidates'][0]['score']==.8
    s.settings=SimpleNamespace(runtime_profile='online',knowledge_backend='milvus_bge')
    s.public_trace=Recorder();retrieve_upgraded(s, RetrievalRequest('焦虑'),reranker=Reranker())
    assert 'retrievalDetails' not in json.dumps(s.public_trace.events)


def test_details_survive_sse_and_owned_history_but_online_strips_them(monkeypatch):
    import app.services.answer_trace as traces
    from app.core.database import Base
    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session
    engine=create_engine('sqlite://');Base.metadata.create_all(engine)
    events=[]
    with Session(engine) as db:
        recorder=traces.TraceRecorder(db,1,1,'s','detail-run',events.append,allow_details=True)
        with recorder.stage('recall') as step:
            step['retrievalDetails']=[dict(channel='dense',total=1,queryIndex=1,method='cosine',candidates=[dict(rank=1,chunkId=9,source='guide',content='facts',score=.9,secret='private')])]
        recorder.finish()
        monkeypatch.setattr(traces,'offline_details_enabled',lambda:True)
        saved=traces.load_answer_trace(db,1,1,'detail-run')
        assert saved['steps'][0]==events[-1]['step']
        assert traces.load_answer_trace(db,2,1,'detail-run') is None
        assert 'private' not in json.dumps(saved)
        monkeypatch.setattr(traces,'offline_details_enabled',lambda:False)
        assert 'retrievalDetails' not in json.dumps(traces.load_answer_trace(db,1,1,'detail-run'))


def test_mysql_trace_column_can_hold_multistage_utf8_details():
    from sqlalchemy.schema import CreateTable
    from sqlalchemy.dialects import mysql, sqlite
    from app.models.answer_trace import PublicAnswerTrace
    assert 'MEDIUMTEXT' in str(CreateTable(PublicAnswerTrace.__table__).compile(dialect=mysql.dialect()))
    assert 'MEDIUMTEXT' not in str(CreateTable(PublicAnswerTrace.__table__).compile(dialect=sqlite.dialect()))
