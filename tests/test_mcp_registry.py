from app.services.mcp import ToolRegistry
import pytest

def test_registry_discovers_schema_and_rejects_unknown_arguments():
    registry = ToolRegistry()
    registry.register('echo', 'Echo a string', {'type':'object','properties':{'text':{'type':'string'}},'required':['text'],'additionalProperties':False}, lambda args: args)
    assert registry.schemas()['echo']['parameters']['required'] == ['text']
    assert registry.call('echo', {'text':'hello'}) == {'text':'hello'}
    with pytest.raises(ValueError): registry.call('echo', {'text':'hello', 'user_id':2})
    with pytest.raises(PermissionError): registry.call('unknown', {})

def test_memory_search_is_relevant_and_user_isolated(tmp_path):
    from app.services.memory import AgentMemoryStore
    memory = AgentMemoryStore(str(tmp_path/'memory.sqlite'))
    memory.remember_explicit(1,'a','请记住：我喜欢运动跑步')
    memory.remember_explicit(1,'a','请记住：我不喜欢咖啡')
    memory.remember_explicit(2,'b','请记住：跑步秘密')
    from types import SimpleNamespace
    import json
    memory.selector=SimpleNamespace(complete=lambda *a,**k:json.dumps({'intent':'CHAT','selected_skills':[],'selected_memory_ids':[1]}))
    result = memory.search(1,'跑步')
    assert len(result) == 1 and result[0]['user_id'] == 1
    memory.selector=SimpleNamespace(complete=lambda *a,**k:json.dumps({'intent':'CHAT','selected_skills':[],'selected_memory_ids':[]}))
    assert memory.search(1,'不存在') == []

def test_real_mcp_memory_transport_discovers_and_calls():
    from app.services.mcp import McpClient
    registry = ToolRegistry()
    registry.register('echo','Echo',{'type':'object','properties':{'text':{'type':'string'}},'required':['text'],'additionalProperties':False},lambda args:args)
    with McpClient(registry) as connection:
        assert connection.schemas()['echo']['parameters']['type'] == 'object'
        assert connection.call('echo',{'text':'hello'}) == {'text':'hello'}

def test_sql_store_memory_survives_and_does_not_resurrect_deleted_legacy(tmp_path):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session
    from app.core.database import Base
    from app.services.memory import AgentMemoryStore
    from app.services.memory import SQLAgentMemoryStore
    legacy=AgentMemoryStore(str(tmp_path/'legacy.sqlite'))
    memory_id=legacy.remember_explicit(1,'s','请记住：我喜欢跑步')
    engine=create_engine('sqlite://')
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        memory=SQLAgentMemoryStore(db,str(tmp_path/'legacy.sqlite'))
        assert memory.list(1)[0]['id']==memory_id
        assert memory.delete(1,memory_id)
        assert SQLAgentMemoryStore(db,str(tmp_path/'legacy.sqlite')).list(1)==[]


def test_mcp_handler_executes_on_caller_thread():
    import threading
    from app.services.mcp import McpClient
    registry=ToolRegistry()
    registry.register('thread','Thread',{'type':'object','properties':{},'additionalProperties':False},lambda args:threading.get_ident())
    with McpClient(registry) as connection:
        assert connection.call('thread',{})==threading.get_ident()

def test_failed_execution_is_retryable_and_success_is_idempotent():
    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session
    from app.core.database import Base
    from app.models.entities import ToolExecution
    from app.services.business_tools import ToolContext,execute_registered
    engine=create_engine('sqlite://');Base.metadata.create_all(engine)
    calls=[]
    registry=ToolRegistry()
    def effect(args):
        calls.append(args)
        if len(calls)==1: raise RuntimeError('temporary failure')
        return {'ok':True}
    registry.register('effect','Effect',{'type':'object','properties':{},'additionalProperties':False},effect)
    with Session(engine) as db:
        context=ToolContext(1,'s','r')
        with pytest.raises(RuntimeError): execute_registered(db,context,registry,'effect',{})
        assert db.query(ToolExecution).one().status=='FAILED'
        assert execute_registered(db,context,registry,'effect',{})=={'ok':True}
        assert execute_registered(db,context,registry,'effect',{})=={'ok':True}
        assert len(calls)==2

def test_native_decision_stream_outputs_tokens_but_suppresses_envelopes(monkeypatch):
    import asyncio,json
    from app.services.ai import AiClient
    from app.core.config import Settings
    chunks=['hello',' world']
    class Response:
        async def __aenter__(self): return self
        async def __aexit__(self,*args): pass
        def raise_for_status(self): pass
        async def aiter_lines(self):
            for text in chunks:
                yield 'data: '+json.dumps({'choices':[{'delta':{'content':text}}]})
            yield 'data: [DONE]'
    class Client:
        def __init__(self,*args,**kwargs): pass
        async def __aenter__(self): return self
        async def __aexit__(self,*args): pass
        def stream(self,*args,**kwargs): return Response()
    monkeypatch.setattr('app.services.ai.httpx.AsyncClient',Client)
    client=AiClient(Settings(_env_file=None,ai_provider='openai'))
    events=[]
    result=asyncio.run(client._stream_decision({},events.append))
    assert ''.join(e['content'] for e in events)=='hello world'
    assert result['choices'][0]['message']['content']=='hello world'
    chunks[:]=['{','"answer":"hello"}'];events.clear()
    result=asyncio.run(client._stream_decision({},events.append))
    assert events==[]
