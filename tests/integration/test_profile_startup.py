"""Profile configuration and IDE startup regression coverage."""
from pathlib import Path
import xml.etree.ElementTree as ET
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[2]


def test_online_uses_shared_credentials_but_not_shared_mode(tmp_path, monkeypatch):
    from apps.online import settings as module
    (tmp_path / 'apps/online').mkdir(parents=True)
    (tmp_path / '.env').write_text('AI_PROVIDER=ollama\nOPENAI_API_KEY=test-only\nKNOWLEDGE_BACKEND=milvus_bge\nLOCAL_RAG_AUTOSTART=true\nSERVER_PORT=9999\n')
    monkeypatch.setattr(module, 'PROJECT_ROOT', tmp_path)
    for key in ('KNOWLEDGE_BACKEND','LOCAL_RAG_AUTOSTART','RISK_ASSESSMENT_SOURCE','RERANKER_PROVIDER','EMOTION_CLASSIFIER_ENABLED'):
        monkeypatch.delenv(key, raising=False)
    settings = module.load_settings()
    assert settings.ai_provider == 'ollama'
    assert settings.openai_api_key == 'test-only'
    assert settings.knowledge_backend == 'chroma_bm25'
    assert not settings.local_rag_autostart
    assert settings.server_port == 8080


def test_profile_environment_overrides_common_file(tmp_path, monkeypatch):
    from apps.online import settings as module
    (tmp_path / 'apps/online').mkdir(parents=True)
    (tmp_path / '.env').write_text('OPENAI_MODEL=shared\n')
    (tmp_path / 'apps/online/.env').write_text('OPENAI_MODEL=profile\nSERVER_PORT=18080\n')
    monkeypatch.setattr(module, 'PROJECT_ROOT', tmp_path)
    assert module.load_settings().openai_model == 'profile'
    monkeypatch.setenv('OPENAI_MODEL','environment')
    assert module.load_settings().openai_model == 'environment'
    assert module.load_settings(openai_model='explicit').openai_model == 'explicit'


def test_both_run_commands_use_separate_ports(monkeypatch):
    from apps.online import main as online
    from apps.offline import main as offline
    for key in ('SERVER_PORT','KNOWLEDGE_BACKEND','RERANKER_PROVIDER','LOCAL_RAG_AUTOSTART','EMOTION_CLASSIFIER_ENABLED'):
        monkeypatch.delenv(key, raising=False)
    with patch('uvicorn.run') as run:
        online.run()
        assert run.call_args.kwargs['port'] == 8080
        offline.run()
        assert run.call_args.kwargs['port'] == 8082


def test_ide_does_not_require_env_plugin_files():
    if not (ROOT / '.run').is_dir():
        pytest.skip('Local IDE run configurations are unavailable')
    modules = set()
    for path in (ROOT / '.run').glob('*.xml'):
        config = ET.parse(path).getroot().find('configuration')
        values = {item.attrib['name']:item.attrib.get('value') for item in config.findall('option')}
        assert not values.get('ENV_FILES'), f'{path.name} still delegates env loading to the IDE'
        modules.add(values['SCRIPT_NAME'])
    # The accepted local stack now owns both the offline app and LoRA gateway.
    assert {'apps.online.main','experiments.qwen3_bonus.local_stack'} <= modules


def test_startup_seeding_does_not_call_embedding_or_model_services():
    from app.core import bootstrap
    from app.core.config import Settings
    from unittest.mock import MagicMock
    settings = Settings(_env_file=None, knowledge_vector_enabled=True, paid_api_enabled=True)
    db = MagicMock()
    db.query.return_value.count.return_value = 2
    with patch.object(bootstrap, 'get_settings', return_value=settings), patch.object(bootstrap, 'KnowledgeService') as knowledge:
        bootstrap.seed_data(db)
    used = knowledge.call_args.args[1]
    assert not used.knowledge_vector_enabled, 'startup should seed SQL; queries build optional model indexes lazily'
    assert settings.knowledge_vector_enabled, 'runtime retrieval must remain enabled'


def test_main_files_can_be_run_directly_from_ide():
    import runpy
    for profile in ('online', 'offline'):
        namespace = runpy.run_path(str(ROOT / f'apps/{profile}/main.py'), run_name=f'probe_{profile}')
        assert callable(namespace['create_app'])


def test_complex_profile_uses_shared_mysql_while_light_profile_keeps_sqlite(tmp_path, monkeypatch):
    from apps.online import settings as online
    from apps.offline import settings as offline
    (tmp_path / '.env').write_text('DATABASE_URL=mysql+pymysql://user:pass@localhost:13306/business\n')
    monkeypatch.setattr(online,'PROJECT_ROOT',tmp_path)
    monkeypatch.setattr(offline,'PROJECT_ROOT',tmp_path)
    for key in ('DATABASE_URL','KNOWLEDGE_BACKEND','RERANKER_PROVIDER','LOCAL_RAG_AUTOSTART','EMOTION_CLASSIFIER_ENABLED'):
        monkeypatch.delenv(key,raising=False)
    assert online.load_settings().database_url.startswith('sqlite:')
    assert offline.load_settings().database_url.startswith('mysql+pymysql:')
