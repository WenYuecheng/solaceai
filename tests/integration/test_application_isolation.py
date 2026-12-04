from pathlib import Path
import ast
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def test_core_has_no_application_or_evaluation_imports():
    core = ROOT / 'packages/core/app'
    assert core.is_dir(), 'shared core package has not been extracted'
    forbidden = ('apps', 'app.online', 'app.offline', 'evaluation.suites', 'evaluation')
    violations = []
    for path in core.rglob('*.py'):
        for node in ast.walk(ast.parse(path.read_text())):
            names = ([node.module or ''] if isinstance(node, ast.ImportFrom) else
                     [a.name for a in node.names] if isinstance(node, ast.Import) else [])
            for name in names:
                if any(name == p or name.startswith(p + '.') for p in forbidden):
                    violations.append(f'{path.relative_to(core)}:{node.lineno}: {name}')
    assert not violations, '\n'.join(violations)


def test_online_rejects_local_backend():
    from apps.online.settings import load_settings
    import pytest
    with pytest.raises(ValueError, match='online'):
        load_settings(_env_file=None, knowledge_backend='milvus_bge')


def test_profiles_have_separate_defaults(monkeypatch):
    for key in ("DATABASE_URL", "KNOWLEDGE_BACKEND", "RISK_ASSESSMENT_SOURCE", "EMOTION_CLASSIFIER_ENABLED", "LOCAL_RAG_AUTOSTART", "RERANKER_PROVIDER"):
        monkeypatch.delenv(key, raising=False)
    from apps.online.settings import load_settings as online
    from apps.offline.settings import load_settings as offline
    a = online(_env_file=None)
    b = offline(_env_file=None)
    assert a.database_url != b.database_url
    assert a.agent_memory_path != b.agent_memory_path
    assert not a.local_rag_autostart
    assert b.knowledge_backend == 'milvus_bge'


def test_online_import_does_not_load_offline_or_evaluation():
    code = '''
import sys
from apps.online.settings import load_settings
from apps.online.main import create_app
app = create_app(load_settings(_env_file=None, ai_provider='mock', knowledge_vector_enabled=False))
assert any(getattr(r, 'path', '') == '/actuator/health' for r in app.routes)
assert not any(n.startswith(('apps.offline', 'apps.rag_worker', 'evaluation', 'torch', 'pymilvus')) for n in sys.modules)
'''
    result = subprocess.run([sys.executable, '-c', code], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
