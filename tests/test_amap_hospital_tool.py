import pytest
from app.core.config import Settings


def settings(tmp_path, **kwargs):
    return Settings(_env_file=None, amap_enabled=True, amap_api_key='test-secret', amap_usage_path=str(tmp_path/'amap.sqlite'), **kwargs)


def test_disabled_never_returns_mock_hospitals(tmp_path):
    from app.services.amap import AmapHospitalService
    result = AmapHospitalService(settings(tmp_path, amap_daily_call_limit=0)).search('成都', '精神卫生中心', 3)
    assert result['status'] == 'unavailable' and result['hospitals'] == []


def test_mcp_parses_only_medical_pois_and_does_not_invent_phone(tmp_path, monkeypatch):
    from app.services.amap import AmapHospitalService
    svc = AmapHospitalService(settings(tmp_path))
    calls=[]
    async def remote(city, category):
        calls.append((city, category))
        return {'pois': [{'id':'B123', 'name':'测试医院', 'address':'测试路1号', 'typecode':'090210'}, {'id':'B456', 'name':'药店', 'address':'测试路2号', 'typecode':'090600'}]}
    monkeypatch.setattr(svc, '_remote', remote)
    result=svc.search('成都', '精神卫生中心', 3)
    assert len(result['hospitals']) == 1
    assert result['hospitals'][0]['name'] == '测试医院'
    assert 'tel' not in result['hospitals'][0]
    assert result['source'] == '高德地图 MCP'
    assert 'test-secret' not in str(result)
    assert svc.search('成都','精神卫生中心',3)['hospitals'] == result['hospitals']
    assert len(calls)==1


def test_timeout_is_not_replaced_by_fake_results(tmp_path, monkeypatch):
    from app.services.amap import AmapHospitalService
    svc = AmapHospitalService(settings(tmp_path))
    async def remote(*args): raise TimeoutError('secret URL')
    monkeypatch.setattr(svc, '_remote', remote)
    with pytest.raises(RuntimeError, match='医院信息暂时无法核实') as exc:
        svc.search('成都', '精神卫生中心', 3)
    assert 'secret' not in str(exc.value)


def test_registry_requires_explicit_user_city_and_sends_only_enum(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from app.services.agent_tools import agent_tool_registry
    from app.services.amap import AmapHospitalService
    calls=[]
    monkeypatch.setattr(AmapHospitalService, 'search', lambda self,*args: calls.append(args) or {'status':'ok','hospitals':[]})
    runtime = SimpleNamespace(settings=settings(tmp_path), history=[], _active_tool_state={'input':'我想找附近的医院'})
    registry=agent_tool_registry(runtime)
    assert registry.call('search_hospital', {'city':'成都'})['result']['status']=='needs_city'
    assert not calls
    runtime._active_tool_state={'input':'我在成都，想找医院，我的手机号是13800000000'}
    registry.call('search_hospital', {'city':'成都','category':'医院心理科'})
    assert calls==[('成都','医院心理科',3)]
    with pytest.raises(ValueError): registry.call('search_hospital', {'city':'成都','category':'我抑郁了 13800000000'})


def test_persistent_daily_quota_blocks_a_second_uncached_query(tmp_path, monkeypatch):
    from app.services.amap import AmapHospitalService
    svc=AmapHospitalService(settings(tmp_path,amap_daily_call_limit=1))
    async def remote(*args): return {'pois':[]}
    monkeypatch.setattr(svc,'_remote',remote)
    assert svc.search('成都','精神卫生中心')['status']=='no_results'
    assert svc.search('北京','精神卫生中心')['status']=='unavailable'


def test_http_log_filter_removes_api_key():
    import logging
    from app.services.amap import _RedactKey
    record=logging.LogRecord('httpx',logging.INFO,'',0,'Request %s',('https://mcp.amap.com/mcp?key=test-secret',),None)
    _RedactKey().filter(record)
    assert 'test-secret' not in record.getMessage()


def test_key_is_also_removed_from_exception_traceback():
    import logging
    import httpx
    from app.services.amap import _RedactKey
    try:
        raise httpx.HTTPStatusError('https://mcp.amap.com/mcp?key=test-secret', request=httpx.Request('POST','https://mcp.amap.com/mcp?key=test-secret'), response=httpx.Response(500))
    except Exception:
        import sys
        record=logging.LogRecord('mcp.client.streamable_http',logging.ERROR,'',0,'Error in post_writer',(),sys.exc_info())
    _RedactKey().filter(record)
    assert 'test-secret' not in logging.Formatter().format(record)


def test_non_city_sensitive_text_is_rejected_before_remote_call(tmp_path, monkeypatch):
    from app.services.amap import AmapHospitalService
    svc=AmapHospitalService(settings(tmp_path))
    async def remote(*args): pytest.fail('must never transmit non-city text')
    monkeypatch.setattr(svc,'_remote',remote)
    with pytest.raises(ValueError): svc.search('最近焦虑失眠','精神卫生中心')


def test_slow_provider_has_bounded_total_wait(tmp_path, monkeypatch):
    import asyncio, time
    from app.services.amap import AmapHospitalService
    svc=AmapHospitalService(settings(tmp_path,amap_timeout_seconds=1))
    async def remote(*args): await asyncio.sleep(10)
    monkeypatch.setattr(svc,'_remote',remote)
    started=time.monotonic()
    with pytest.raises(RuntimeError): svc.search('成都','精神卫生中心')
    assert time.monotonic()-started < 1.5
