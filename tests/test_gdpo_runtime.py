import json
import math
import shutil
import struct
import tempfile
from pathlib import Path

import pytest

from experiments.qwen3_bonus.common import ROOT


@pytest.fixture
def run_dir():
    path = Path(tempfile.mkdtemp(prefix='.gdpo-runtime-test-', dir=ROOT))
    yield path
    shutil.rmtree(path)


def runtime():
    from experiments.qwen3_bonus import gdpo_runtime
    return gdpo_runtime


def test_runtime_module_available():
    assert (ROOT / 'gdpo_runtime.py').is_file(), 'Bounded runtime has not been implemented'


def test_budget_rounds_cost_reserves_saving_and_enforces_setup():
    budget = runtime().GDPOBudget(rate=36, started_at=1000, quantum_seconds=60)
    first = budget.status(1061, 1, 20)
    assert first['accumulated_cost'] == pytest.approx(1.2)
    assert first['estimated_step_cost'] == pytest.approx(.25)
    assert first['remaining'] == pytest.approx(18.8)
    assert isinstance(first['remaining_steps'], int)
    assert first['setup_exceeded'] is False
    assert budget.status(1241, 1, 20)['should_stop'] is True
    assert budget.status(1241, 2, 20)['setup_exceeded'] is True
    assert budget.status(1241, 3, 20)['setup_exceeded'] is False
    assert budget.release_deadline() <= 1000 + 20 * 100
    assert budget.training_deadline() <= budget.release_deadline() - 120
    assert budget.status(budget.training_deadline() - 10, 3, 20)['should_stop'] is True
    json.dumps(first, allow_nan=False)


@pytest.mark.parametrize('kwargs', [dict(rate=0),dict(rate=math.inf),dict(rate=36,cap_yuan=21),dict(rate=36,reserve_yuan=1),dict(rate=36,quantum_seconds=0)])
def test_budget_refuses_unsafe_settings(kwargs):
    with pytest.raises(ValueError):
        runtime().GDPOBudget(started_at=1000, **kwargs)


def test_budget_rejects_nonfinite_observations_and_future_start():
    budget = runtime().GDPOBudget(36, 1000)
    for args in [(999,0,0),(1001,-1,1),(1001,0,float('nan')),(1001,0,1,119)]:
        with pytest.raises(ValueError):
            budget.status(*args)


def test_save_schedule_deduplicates():
    save = runtime().should_save
    assert not save(1,0)
    assert save(2,0)
    assert save(8,2)
    assert save(7,2,stopping=True)
    assert not save(8,8,stopping=True)


REQUIRED = ['optimizer.pt','dataloader.json','rng.pt']
IDENTITY = {'base_revision':'abc','data_sha256':'def'}


def save_files(path):
    for name in REQUIRED:
        (path / name).write_bytes(b'state')


def test_checkpoint_commit_resume_hashes_and_prunes_after_success(run_dir):
    store = runtime().AtomicCheckpointStore(run_dir)
    one = store.commit(2, save_files, {'identity': IDENTITY}, REQUIRED)
    assert (one / 'COMPLETE.json').is_file()
    result = store.resume(IDENTITY, REQUIRED)
    assert result['step'] == 2 and result['path'] == one
    with pytest.raises(ValueError, match='identity'):
        store.resume({'base_revision':'different'}, REQUIRED)
    def incomplete(path):
        (path/'optimizer.pt').write_bytes(b'only')
    with pytest.raises(ValueError):
        store.commit(8, incomplete, {'identity':IDENTITY}, REQUIRED)
    assert one.is_dir() and store.resume(IDENTITY, REQUIRED)['step'] == 2
    two = store.commit(8, save_files, {'identity':IDENTITY}, REQUIRED)
    assert two.is_dir() and not one.exists()
    (two/'rng.pt').write_bytes(b'tampered')
    with pytest.raises(ValueError, match='hash|integrity'):
        store.resume(IDENTITY, REQUIRED)


def test_checkpoint_rejects_empty_missing_and_escaped_required_files(run_dir):
    store = runtime().AtomicCheckpointStore(run_dir)
    for required in [[],['../outside'],['/tmp/outside']]:
        with pytest.raises(ValueError):
            store.commit(2, save_files, {}, required)
    def empty(path):
        save_files(path)
        (path/'rng.pt').write_bytes(b'')
    with pytest.raises(ValueError):
        store.commit(2, empty, {}, REQUIRED)
    assert store.resume({}, REQUIRED) is None


def test_checkpoint_refuses_symlinks_and_invalid_adapter(run_dir):
    store = runtime().AtomicCheckpointStore(run_dir)
    def symlink(path):
        save_files(path)
        (path/'escape').symlink_to('/etc/hosts')
    with pytest.raises(ValueError):
        store.commit(2, symlink, {}, REQUIRED)
    def bad_adapter(path):
        save_files(path)
        (path/'adapter_config.json').write_text('{"r":8,"lora_alpha":16}')
        (path/'adapter_model.safetensors').write_bytes(b'not valid')
    with pytest.raises(ValueError, match='adapter|safetensors'):
        store.commit(2,bad_adapter,{},REQUIRED)


def test_checkpoint_validates_adapter_and_ignores_uncommitted_directory(run_dir):
    store = runtime().AtomicCheckpointStore(run_dir)
    def valid_adapter(path):
        save_files(path)
        (path/'adapter_config.json').write_text('{"r":8,"lora_alpha":16}')
        header = json.dumps({'layer.lora_A.weight':{'dtype':'F32','shape':[1],'data_offsets':[0,4]}}).encode()
        (path/'adapter_model.safetensors').write_bytes(struct.pack('<Q',len(header))+header+b'\x00'*4)
    store.commit(2,valid_adapter,{'identity':IDENTITY},REQUIRED)
    (run_dir/'global_step_99').mkdir()
    assert store.resume(IDENTITY,REQUIRED)['step'] == 2


def test_setup_does_not_start_a_step_that_cannot_finish_within_two_yuan():
    budget = runtime().GDPOBudget(36,1000)
    status = budget.status(1100,1,40)
    assert status['remaining_steps'] == 0
    assert status['should_stop'] is True


def test_checkpoint_does_not_replace_a_newer_completed_step(run_dir):
    store = runtime().AtomicCheckpointStore(run_dir)
    store.commit(8,save_files,{'identity':IDENTITY},REQUIRED)
    with pytest.raises(ValueError,match='newer|increase'):
        store.commit(2,save_files,{'identity':IDENTITY},REQUIRED)
    assert store.resume(IDENTITY,REQUIRED)['step'] == 8


def test_budget_rejects_numeric_overflow_instead_of_emitting_infinity():
    with pytest.raises(ValueError):
        runtime().GDPOBudget(rate=1e-320,started_at=1000)
    budget = runtime().GDPOBudget(rate=1e308,started_at=1000)
    with pytest.raises(ValueError):
        budget.status(1001,0,1.7e308)


def test_step_two_must_finish_before_conservative_setup_deadline():
    budget = runtime().GDPOBudget(36,1000)
    status = budget.status(budget.setup_deadline(),2,1)
    assert status['accumulated_cost'] <= 2
    assert status['setup_exceeded'] is True
    assert status['should_stop'] is True
