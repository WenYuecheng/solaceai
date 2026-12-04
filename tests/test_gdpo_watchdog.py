import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

from experiments.qwen3_bonus.common import ROOT, write_json


@pytest.fixture
def run_dir():
    path = Path(tempfile.mkdtemp(prefix='.gdpo-watchdog-test-',dir=ROOT))
    yield path
    shutil.rmtree(path)


def watchdog():
    from experiments.qwen3_bonus import gdpo_watchdog
    return gdpo_watchdog


def test_watchdog_module_available():
    assert (ROOT/'gdpo_watchdog.py').is_file(), 'Independent watchdog has not been implemented'


@pytest.mark.parametrize('argv',[None,'echo stopped',[],['sh','-c','echo bad'],['/bin/sh','-c','echo bad'],[sys.executable,'-c','pass'],[sys.executable,'a\x00b']])
def test_shutdown_requires_explicit_validated_argv(argv):
    with pytest.raises(ValueError):
        watchdog().validate_shutdown_argv(argv)


def test_shutdown_argv_accepts_harmless_script_without_shell(run_dir):
    script = run_dir/'shutdown.py'
    script.write_text('print("done")')
    assert watchdog().validate_shutdown_argv([sys.executable,str(script)]) == [sys.executable,str(script)]


def test_independent_watchdog_stops_hung_child_without_metrics_and_releases(run_dir):
    child = run_dir/'child.py'
    child.write_text('import os,signal,time\nfrom pathlib import Path\nsignal.signal(signal.SIGTERM,signal.SIG_IGN)\nPath(__file__).with_suffix(".pid").write_text(str(os.getpid()))\ntime.sleep(30)\n')
    released = run_dir/'released'
    shutdown = run_dir/'shutdown.py'
    shutdown.write_text('from pathlib import Path\nimport sys\nPath(sys.argv[1]).write_text("released")\n')
    now = time.time()
    config = {'run':str(run_dir),'training_argv':[sys.executable,str(child)],
              'shutdown_argv':[sys.executable,str(shutdown),str(released)],
              'budget':{'rate':1.,'started_at':now,'quantum_seconds':1},
              'training_deadline':now+.4,'release_deadline':now+1.2,
              'save_seconds':120,'term_grace_seconds':.2,'kill_grace_seconds':.1,'poll_seconds':.02}
    write_json(run_dir/'watchdog.json',config)
    process = subprocess.Popen([sys.executable,'-m','experiments.qwen3_bonus.gdpo_watchdog','--config',str(run_dir/'watchdog.json')],start_new_session=True)
    try:
        assert process.wait(timeout=6) == 0
        assert (run_dir/'STOP_REQUESTED.json').is_file()
        assert released.read_text() == 'released'
        child_pid = int((run_dir/'child.pid').read_text())
        with pytest.raises(ProcessLookupError):
            os.kill(child_pid,0)
        result = json.loads((run_dir/'watchdog_result.json').read_text())
        assert result['shutdown_returncode'] == 0
        assert result['terminated'] and result['killed']
        assert result['shutdown_started_at'] <= now+2
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()


def test_launch_validation_prevents_paid_start_without_shutdown(run_dir):
    from experiments.qwen3_bonus.gdpo_runtime import GDPOBudget
    with pytest.raises(ValueError):
        watchdog().launch_watchdog(run_dir,[sys.executable,'-V'],GDPOBudget(1,time.time()),None)
    assert not (run_dir/'watchdog.json').exists()


def test_watchdog_releases_if_training_cannot_start(run_dir):
    from experiments.qwen3_bonus.gdpo_runtime import GDPOBudget
    released = run_dir/'released'
    script = run_dir/'shutdown.py'
    script.write_text('from pathlib import Path\nPath(__file__).with_name("released").write_text("yes")')
    config = {'run':str(run_dir),'training_argv':['/definitely/missing/executable'],
              'shutdown_argv':[sys.executable,str(script)],
              'budget':{'rate':1,'started_at':time.time()}}
    result = watchdog().run_watchdog(config)
    assert result['shutdown_returncode'] == 0
    assert result['launch_error']
    assert released.read_text() == 'yes'


def test_setup_guard_uses_completed_marker_and_remains_bounded_without_logs(run_dir):
    from experiments.qwen3_bonus.gdpo_runtime import GDPOBudget
    budget = GDPOBudget(36,1000)
    assert watchdog().setup_complete(run_dir,budget) is False
    write_json(run_dir/'progress.json',{'completed_step':1,'first_two_completed_at':1100})
    assert watchdog().setup_complete(run_dir,budget) is False
    write_json(run_dir/'progress.json',{'completed_step':2,'first_two_completed_at':1100})
    assert watchdog().setup_complete(run_dir,budget) is True
    write_json(run_dir/'progress.json',{'completed_step':2,'first_two_completed_at':1400})
    assert watchdog().setup_complete(run_dir,budget) is False


def test_public_launch_detaches_and_releases_after_completed_child(run_dir):
    from experiments.qwen3_bonus.gdpo_runtime import GDPOBudget
    child = run_dir/'complete.py'
    child.write_text('print("completed")')
    shutdown = run_dir/'shutdown.py'
    shutdown.write_text('from pathlib import Path\nPath(__file__).with_name("released").write_text("yes")')
    process = watchdog().launch_watchdog(run_dir,[sys.executable,str(child)],
                  GDPOBudget(1,time.time()),[sys.executable,str(shutdown)],poll_seconds=.02)
    assert os.getpgid(process.pid) == process.pid
    assert process.wait(timeout=5) == 0
    assert (run_dir/'released').read_text() == 'yes'
    assert json.loads((run_dir/'watchdog_result.json').read_text())['training_returncode'] == 0


def retry_fixture(run_dir, *, completed=0):
    from experiments.qwen3_bonus.gdpo_runtime import GDPOBudget
    from dataclasses import asdict
    budget = GDPOBudget(36,1000)
    identity = {'base_revision':'fixed','data_sha256':'frozen'}
    write_json(run_dir/'launch.json',{'budget':asdict(budget),'identity':identity,'seed':3407,'resume':False})
    write_json(run_dir/'progress.json',{'completed_step':completed,'first_two_completed_at':1100 if completed>=2 else None,
                                      'identity':identity,'budget':{'longest_step_seconds':1}})
    (run_dir/'training.log').write_text('torch.OutOfMemoryError: CUDA out of memory\n')
    argv = [sys.executable,str(run_dir/'child.py'),'--gpu-memory','.45','--max-num-seqs','2']
    return budget,identity,argv


def test_oom_retry_before_updates_changes_resources_once_and_preserves_identity(run_dir):
    budget,identity,argv = retry_fixture(run_dir)
    retry = watchdog().prepare_oom_retry(run_dir,budget,argv,retry_count=0,now=1050)
    assert retry['resume'] is False and retry['retry_count'] == 1
    assert retry['training_argv'][-4:] == ['--gpu-memory','0.4','--max-num-seqs','1']
    launch = json.loads((run_dir/'launch.json').read_text())
    assert launch['identity'] == identity and launch['seed'] == 3407
    assert launch['retry_count'] == 1
    assert watchdog().prepare_oom_retry(run_dir,budget,retry['training_argv'],retry_count=1,now=1050) is None


def test_oom_retry_requires_exact_completed_checkpoint_and_identity(run_dir):
    from experiments.qwen3_bonus.gdpo_runtime import AtomicCheckpointStore
    budget,identity,argv = retry_fixture(run_dir,completed=2)
    assert watchdog().prepare_oom_retry(run_dir,budget,argv,retry_count=0,now=1101) is None
    required = ['actor/model_world_size_1_rank_0.pt','actor/optim_world_size_1_rank_0.pt',
                'actor/extra_state_world_size_1_rank_0.pt','data.pt','driver_rng.pt',
                'actor/lora_adapter/adapter_model.safetensors','actor/lora_adapter/adapter_config.json']
    def save(stage):
        import struct
        for name in required[:5]:
            path = stage/name
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(b'state')
        adapter = stage/'actor/lora_adapter'
        adapter.mkdir()
        (adapter/'adapter_config.json').write_text('{"r":8,"lora_alpha":16}')
        header=json.dumps({'layer.lora_A.weight':{'dtype':'F32','shape':[1],'data_offsets':[0,4]}}).encode()
        (adapter/'adapter_model.safetensors').write_bytes(struct.pack('<Q',len(header))+header+b'\0'*4)
    store = AtomicCheckpointStore(run_dir/'checkpoints')
    path = store.commit(2,save,{'identity':identity},required)
    (path/'data.pt').write_bytes(b'corrupt')
    assert watchdog().prepare_oom_retry(run_dir,budget,argv,retry_count=0,now=1101) is None
    (path/'data.pt').write_bytes(b'state')
    retry = watchdog().prepare_oom_retry(run_dir,budget,argv,retry_count=0,now=1101)
    assert retry['resume'] is True and retry['completed_step'] == 2
    assert json.loads((run_dir/'progress.json').read_text())['first_two_completed_at'] == 1100


@pytest.mark.parametrize('case',['not_oom','expired_setup','uncheckpointed','wrong_identity','no_lower_resource','prior_retry','old_attempt_log'])
def test_oom_retry_fails_closed_without_replaying_updates(run_dir,case):
    budget,identity,argv = retry_fixture(run_dir)
    now=1050
    log_start=0
    if case=='not_oom':(run_dir/'training.log').write_text('ordinary exception')
    elif case=='expired_setup':now=budget.setup_deadline()
    elif case=='uncheckpointed':write_json(run_dir/'progress.json',{'completed_step':1,'identity':identity})
    elif case=='wrong_identity':write_json(run_dir/'progress.json',{'completed_step':0,'identity':{'base_revision':'changed'}})
    elif case=='no_lower_resource':argv[argv.index('--gpu-memory')+1]='.3'
    elif case=='prior_retry':
        launch=json.loads((run_dir/'launch.json').read_text());launch['retry_count']=1
        write_json(run_dir/'launch.json',launch)
    elif case=='old_attempt_log':log_start=(run_dir/'training.log').stat().st_size
    assert watchdog().prepare_oom_retry(run_dir,budget,argv,retry_count=0,now=now,log_start=log_start) is None
    assert not json.loads((run_dir/'launch.json').read_text()).get('retry_count') or case=='prior_retry'


def test_supervisor_owns_one_real_oom_retry_then_releases(run_dir):
    from experiments.qwen3_bonus.gdpo_runtime import GDPOBudget
    from dataclasses import asdict
    child=run_dir/'child.py'
    child.write_text('import json,sys\nfrom pathlib import Path\np=Path(__file__).with_name("attempts")\nn=int(p.read_text())+1 if p.exists() else 1\np.write_text(str(n))\nif n==1:\n print("CUDA out of memory",flush=True)\n sys.exit(1)\nassert sys.argv[-4:]==["--gpu-memory","0.4","--max-num-seqs","1"]\n')
    shutdown=run_dir/'shutdown.py'
    shutdown.write_text('from pathlib import Path\nPath(__file__).with_name("released").write_text("yes")')
    budget=GDPOBudget(1,time.time())
    write_json(run_dir/'launch.json',{'budget':asdict(budget),'identity':{'base_revision':'fixed'},'seed':3407,'resume':False})
    result=watchdog().run_watchdog({'run':str(run_dir),'budget':asdict(budget),
          'training_argv':[sys.executable,str(child),'--gpu-memory','.45'],
          'shutdown_argv':[sys.executable,str(shutdown)],'poll_seconds':.01})
    assert (run_dir/'attempts').read_text()=='2'
    assert result['retry_count']==1 and result['training_returncode']==0
    assert (run_dir/'released').read_text()=='yes'
    assert 'GDPO OOM retry 1' in (run_dir/'training.log').read_text()


def test_supervisor_never_retries_second_oom(run_dir):
    from experiments.qwen3_bonus.gdpo_runtime import GDPOBudget
    from dataclasses import asdict
    child=run_dir/'oom.py'
    child.write_text('import sys\nfrom pathlib import Path\np=Path(__file__).with_name("attempts")\np.write_text(str(int(p.read_text())+1 if p.exists() else 1))\nprint("torch.OutOfMemoryError",flush=True)\nsys.exit(1)')
    shutdown=run_dir/'shutdown.py'
    shutdown.write_text('from pathlib import Path\nPath(__file__).with_name("released").write_text("yes")')
    budget=GDPOBudget(1,time.time())
    write_json(run_dir/'launch.json',{'budget':asdict(budget),'identity':{'base_revision':'fixed'},'seed':3407,'resume':False})
    result=watchdog().run_watchdog({'run':str(run_dir),'budget':asdict(budget),
          'training_argv':[sys.executable,str(child)],
          'shutdown_argv':[sys.executable,str(shutdown)],'poll_seconds':.01})
    assert (run_dir/'attempts').read_text()=='2'
    assert result['retry_count']==1 and result['training_returncode']==1
    assert len(result['attempts'])==2
    assert (run_dir/'released').read_text()=='yes'


def test_oom_retry_rejects_checkpoint_that_lags_completed_updates(run_dir):
    budget,identity,argv=retry_fixture(run_dir,completed=8)
    checkpoint=run_dir/'checkpoints'
    checkpoint.mkdir()
    write_json(checkpoint/'latest.json',{'step':2,'directory':'global_step_2'})
    assert watchdog().prepare_oom_retry(run_dir,budget,argv,retry_count=0,now=1101) is None


def test_retry_rechecks_budget_after_checkpoint_integrity_work(run_dir,monkeypatch):
    from experiments.qwen3_bonus.gdpo_runtime import GDPOBudget
    from dataclasses import asdict
    module=watchdog()
    child=run_dir/'oom.py'
    child.write_text('import sys\nfrom pathlib import Path\np=Path(__file__).with_name("attempts")\np.write_text(str(int(p.read_text())+1 if p.exists() else 1))\nprint("CUDA out of memory",flush=True)\nsys.exit(1)')
    shutdown=run_dir/'shutdown.py'
    shutdown.write_text('pass')
    budget=GDPOBudget(1,time.time())
    write_json(run_dir/'launch.json',{'budget':asdict(budget),'identity':{'base_revision':'fixed'},'seed':3407,'resume':False})
    original=module.prepare_oom_retry
    def verification_used_remaining_time(*args,**kwargs):
        result=original(*args,**kwargs)
        monkeypatch.setattr(module.time,'time',lambda:budget.training_deadline()+1)
        return result
    monkeypatch.setattr(module,'prepare_oom_retry',verification_used_remaining_time)
    result=module.run_watchdog({'run':str(run_dir),'budget':asdict(budget),
          'training_argv':[sys.executable,str(child)],'shutdown_argv':[sys.executable,str(shutdown)],'poll_seconds':.01})
    assert (run_dir/'attempts').read_text()=='1'
    assert result['retry_count']==0
