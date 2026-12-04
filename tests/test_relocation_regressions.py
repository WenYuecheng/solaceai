"""Exercise relocated entry points without databases, models or remote calls."""
import importlib
import shlex
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('package', ['evaluation.suites'])
def test_rag_entry_seeds_canonical_knowledge(package, tmp_path, monkeypatch):
    module = importlib.import_module(package + '.rag')
    from app.core.config import Settings
    dataset = tmp_path / 'cases.json'
    dataset.write_text('[]')
    settings = Settings(_env_file=None, rag_eval_dataset=str(dataset),
                        rag_eval_output=str(tmp_path / 'report.json'))
    seeded = []
    monkeypatch.setattr('app.core.config.get_settings', lambda: settings)
    monkeypatch.setattr('app.core.bootstrap.create_schema', lambda: None)
    monkeypatch.setattr('app.core.database.SessionLocal', lambda: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr('app.services.knowledge.KnowledgeService',
                        lambda *args: SimpleNamespace(ensure_source=lambda name, text: seeded.append(name)))
    module.evaluate()
    assert set(seeded) == {p.name for p in (ROOT / 'packages/core/app/knowledge').glob('*.md')}
    assert len(seeded) == 39


@pytest.mark.parametrize('package', ['evaluation.suites'])
def test_snapshot_tracks_active_skills_and_both_strategy_implementations(package, tmp_path):
    module = importlib.import_module(package + '.snapshot')
    from app.core.config import Settings
    paths = ['packages/core/app/skills/example/SKILL.md', 'apps/offline/assessment.py',
             'apps/online/retrieval.py', 'evaluation/suites/rag.py', 'packages/core/app/agents/graph_runtime.py']
    for name in paths:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('version one')
    dataset = tmp_path / 'data.json'
    dataset.write_text('[]')
    sources = module.runtime_sources(tmp_path)
    assert {str(p.relative_to(tmp_path)) for p in sources} == set(paths)
    first = module.evaluation_snapshot(Settings(_env_file=None), dataset, sources)['snapshotId']
    (tmp_path / paths[0]).write_text('version two')
    assert module.evaluation_snapshot(Settings(_env_file=None), dataset, sources)['snapshotId'] != first


def test_relocated_compose_resolves_project_build_data_and_env():
    directory = ROOT / 'deploy/compose'
    full = yaml.safe_load((directory / 'docker-compose.yml').read_text())['services']['app']
    context = full['build']
    assert (directory / context / 'Dockerfile').resolve() == ROOT / 'Dockerfile'
    assert (directory / full['volumes'][0].split(':')[0]).resolve() == ROOT / 'data'
    light = yaml.safe_load((directory / 'docker-compose.light.yml').read_text())['services']['app']
    # Private environment files are provisioned separately, including in clean CI.
    assert (directory / light['env_file']).resolve() == ROOT / 'deploy/env/.env.light'
    assert (directory / light['volumes'][0].split(':')[0]).resolve() == ROOT / 'data'


def test_ci_dependency_files_exist_after_relocation():
    workflow = (ROOT / '.github/workflows/test.yml').read_text()
    assert '-r deploy/requirements/requirements-dev.txt' in workflow
    assert (ROOT / 'deploy/requirements/requirements-dev.txt').is_file()


@pytest.mark.skipif(shutil.which('rsync') is None, reason='Optional release tool is unavailable')
def test_release_filters_keep_example_and_exclude_relocated_private_env(tmp_path):
    source, destination = tmp_path / 'source', tmp_path / 'release'
    (source / 'deploy/env').mkdir(parents=True)
    (source / 'deploy/env/.env.light').write_text('PRIVATE_SENTINEL')
    (source / '.env.example').write_text('EXAMPLE')
    (source / '.env.custom').write_text('PRIVATE_SENTINEL')
    # Exercise the actual ordered rsync filters from the release entry point.
    script = (ROOT / 'scripts/package-release.sh').read_text()
    command = script[script.index('rsync -a'):script.index('\n\n(', script.index('rsync -a'))]
    args = shlex.split(command.replace('\\\n', ' '))
    filters = args[4:]
    subprocess.run(['rsync', '-a', str(source) + '/', str(destination) + '/', *filters], check=True)
    assert (destination / '.env.example').read_text() == 'EXAMPLE'
    assert not (destination / '.env.custom').exists()
    assert not (destination / 'deploy/env/.env.light').exists()
