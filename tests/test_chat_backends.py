import json
from types import SimpleNamespace
import pytest
from fastapi import HTTPException
from app.core.config import Settings
from app.schemas.dtos import AiMessage


def test_local_request_is_rejected_on_online_profile():
    from app.services.chat_backends import settings_for_backend
    with pytest.raises(HTTPException):
        settings_for_backend(Settings(_env_file=None,runtime_profile='online'),'local')


def test_local_settings_disable_every_remote_paid_path():
    from app.services.chat_backends import settings_for_backend
    from app.services.api_budget import guard_remote,BudgetExceeded
    original=Settings(_env_file=None,runtime_profile='offline',local_model_switch_enabled=True,paid_api_enabled=True)
    selected=settings_for_backend(original,'local')
    assert original.paid_api_enabled and original.chat_backend=='cloud'
    assert selected.chat_backend=='local' and selected.risk_assessment_source=='local'
    assert selected.paid_api_enabled is False
    with pytest.raises(BudgetExceeded):guard_remote(selected,'chat','x','https://api.example',10,10)


def test_local_text_client_only_uses_loopback_and_real_model(monkeypatch):
    from app.services.chat_backends import LocalModelClient
    import httpx
    seen=[]
    def handler(req):
        seen.append(json.loads(req.content));return httpx.Response(200,json={'model':'solace-response','choices':[{'message':{'content':'我在听。'}}]})
    client=LocalModelClient(transport=httpx.MockTransport(handler))
    assert client.complete([AiMessage(role='user',content='我很累')])=='我在听。'
    assert seen[0]['model']=='solace-response'
    with pytest.raises(ValueError):LocalModelClient(url='https://remote.example')


def test_local_planner_retrieves_then_uses_model_instead_of_mock():
    from app.services.chat_backends import LocalDecisionClient
    class Text:
        settings=Settings(_env_file=None)
        def complete(self,messages,**kwargs):return '真实本地候选回答'
    planner=LocalDecisionClient(Text())
    payload={'task':'最近考试焦虑，想看一些资料','history':[],'evidence':[], 'observations':[],'high_risk':False}
    prompt=lambda:[AiMessage(role='user',content=json.dumps(payload,ensure_ascii=False))]
    assert planner.decide(prompt(),{'search_knowledge':{}})['tool']=='search_knowledge'
    payload['observations']=[{'tool':'search_knowledge','result':[]}]
    assert planner.decide(prompt(),{'search_knowledge':{}})=={'answer':'真实本地候选回答'}


def test_local_rules_do_not_claim_cloud_or_save_inferred_memory():
    from app.services.chat_backends import LocalRulesClient
    client=LocalRulesClient()
    data={'task':'最近很焦虑','skills':[{'name':'supportive_response_baseline'}],'memories':[]}
    selection=json.loads(client.complete([AiMessage(role='system',content='上下文选择器'),AiMessage(role='user',content=json.dumps(data))]))
    assert selection['intent']=='CONSULT' and selection['memory_save_content'] is None


def test_complete_local_graph_never_calls_cloud_and_reports_real_classifier(tmp_path,monkeypatch):
    from unittest.mock import Mock
    from sqlalchemy.orm import Session
    from app.services.chat_backends import make_local_runtime,LocalModelClient
    from app.services.ai import AiClient
    from app.core.enums import RiskLevel
    def paid(*args,**kwargs):raise AssertionError('Local turn reached cloud client')
    monkeypatch.setattr(AiClient,'complete',paid)
    seen=[]
    def infer(self,messages,response_format=None):
        seen.append(self.model)
        return '焦虑' if self.model=='solace-emotion' else '听起来备考让你很累，我愿意听你说。'
    monkeypatch.setattr(LocalModelClient,'complete',infer)
    settings=Settings(_env_file=None,runtime_profile='offline',local_model_switch_enabled=True,
        chat_backend='local',agent_memory_path=str(tmp_path/'memory.sqlite'),
        agent_checkpoint_path=str(tmp_path/'checkpoints.sqlite'),knowledge_vector_enabled=False,
        knowledge_rewrite_enabled=False,knowledge_contextual_enabled=False,reranker_enabled=False)
    from sqlalchemy import create_engine
    from app.core.database import Base
    import app.models.entities
    engine=create_engine('sqlite://')
    Base.metadata.create_all(engine)
    db=Session(engine)
    runtime=make_local_runtime(db,settings)
    # Do not require any external knowledge server for this deterministic graph fixture.
    runtime.knowledge.search=lambda *a,**k:[]
    outcome=runtime.run(SimpleNamespace(id=1,display_name='测试'),SimpleNamespace(id=1,public_id='local-test',user_id=1),
        '我想聊聊备考压力','我想聊聊备考压力','a'*32)
    assert '我愿意听你说' in outcome.final_response
    assert set(seen)=={'solace-emotion','solace-response'}
    assert runtime.settings.paid_api_enabled is False


def test_local_cancellation_closes_inflight_generation():
    import asyncio,threading,httpx
    from app.services.chat_backends import LocalModelClient
    cancelled=threading.Event();closed=[]
    async def handler(request):
        try:
            cancelled.set()
            await asyncio.sleep(5)
        finally:closed.append(True)
    client=LocalModelClient(transport=httpx.MockTransport(handler))
    client.cancel_event=cancelled
    import time
    started=time.monotonic()
    with pytest.raises(RuntimeError,match='Cancelled'):
        client.complete([AiMessage(role='user',content='你好')])
    assert time.monotonic()-started<1 and closed


def test_local_forced_final_stream_never_inherits_cloud_stream():
    import asyncio
    from app.services.chat_backends import LocalDecisionClient
    class Text:
        settings=Settings(_env_file=None,ai_provider='openai',paid_api_enabled=False)
        async def _complete(self,messages):return '本地流式回答'
    client=LocalDecisionClient(Text())
    async def read():return [item async for item in client.stream([AiMessage(role='user',content='你好')])]
    assert asyncio.run(read())==['本地流式回答']
