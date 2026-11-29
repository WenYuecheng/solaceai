"""WebSocket-resilient, auto-reaping Google Colab CLI job runner for SolaceAI v3."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time

COLAB_BIN = shutil.which('colab') or str(Path.home() / '.local' / 'bin' / 'colab')
REPO_ROOT = Path(__file__).resolve().parents[2]
V3_ROOT = Path(__file__).resolve().parent
DEFAULT_BUNDLE = V3_ROOT / 'artifacts/solaceai_v3_bundle.tar.gz'
DEFAULT_LOCAL_OUT = V3_ROOT / 'artifacts/remote_run'


def create_bundle(bundle_path: Path = DEFAULT_BUNDLE) -> Path:
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(bundle_path, 'w:gz') as tar:
        for rel in (
            'experiments/__init__.py',
            'experiments/qwen3_bonus/__init__.py',
            'experiments/qwen3_bonus/rewards.py',
            'experiments/solace_v3/__init__.py',
            'experiments/solace_v3/rewards_v3.py',
            'experiments/solace_v3/train_v3.py',
        ):
            p = REPO_ROOT / rel
            if p.is_file():
                tar.add(p, arcname=rel)
        data_dir = V3_ROOT / 'artifacts/data'
        for p in sorted(data_dir.iterdir()):
            if p.is_file() and p.suffix in ('.jsonl', '.json'):
                tar.add(p, arcname=f'v3_data/{p.name}')
        seed_dir = V3_ROOT / 'artifacts/seed_cache'
        if seed_dir.is_dir():
            for p in sorted(seed_dir.rglob('*')):
                if p.is_file():
                    tar.add(p, arcname=f"seed_run/{p.relative_to(seed_dir)}")
    return bundle_path


def run_colab(args: list[str], *, check: bool = True, capture: bool = False, timeout: int | None = 240):
    cmd = [COLAB_BIN, '--auth=oauth2', *args]
    print(f'[colab-v3] $ {" ".join(cmd)}', flush=True)
    if capture:
        res = subprocess.run(cmd, text=True, capture_output=True, timeout=timeout)
        if check and res.returncode != 0:
            print(res.stdout, flush=True)
            print(res.stderr, file=sys.stderr, flush=True)
            raise subprocess.CalledProcessError(res.returncode, cmd, res.stdout, res.stderr)
        return res
    res = subprocess.run(cmd, timeout=timeout)
    if check and res.returncode != 0:
        raise subprocess.CalledProcessError(res.returncode, cmd)
    return res


def exec_remote_py(
    session: str, code: str, *, timeout: int = 180, kernel_timeout: int = 300, retries: int = 4, capture: bool = False
) -> subprocess.CompletedProcess:
    cmd = [COLAB_BIN, '--auth=oauth2', 'exec', '-s', session, '--timeout', str(kernel_timeout)]
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            res = subprocess.run(cmd, input=code, text=True, capture_output=capture, timeout=timeout)
            if res.returncode == 0:
                return res
            last_err = subprocess.CalledProcessError(res.returncode, cmd, res.stdout, res.stderr)
        except subprocess.TimeoutExpired as exc:
            last_err = exc
        if attempt < retries:
            wait = min(5 * attempt, 20)
            print(f'[colab-v3] exec retry {attempt}/{retries} in {wait}s...', flush=True)
            time.sleep(wait)
    assert last_err is not None
    raise last_err


def _download_chunked_tar(
    session: str, remote_selector: str, remote_prefix: str, local_dir: Path, extract_to: Path, chunk_mb: int = 30
) -> bool:
    pack_code = f"""
import hashlib, json, tarfile
from pathlib import Path
src = Path('/content/run_v3')
tar_path = Path({remote_prefix!r} + '.tar')
{remote_selector}
count = 0
with tarfile.open(tar_path, 'w') as tar:
    for p in files_to_pack:
        if p.is_file():
            tar.add(p, arcname=str(p.relative_to(src)))
            count += 1
if count == 0:
    tar_path.unlink(missing_ok=True)
    print('PACK_META:' + json.dumps({{'count': 0, 'parts': []}}), flush=True)
else:
    cb = {int(chunk_mb)} * 1024 * 1024
    parts = []
    h = hashlib.sha256()
    with tar_path.open('rb') as f:
        idx = 0
        while True:
            buf = f.read(cb)
            if not buf:
                break
            h.update(buf)
            pp = Path({remote_prefix!r} + f'.part{{idx:02d}}')
            pp.write_bytes(buf)
            parts.append(str(pp))
            idx += 1
    sz = tar_path.stat().st_size / 1e6
    tar_path.unlink(missing_ok=True)
    print('PACK_META:' + json.dumps({{'count': count, 'size_mb': round(sz, 2), 'sha256': h.hexdigest(), 'parts': parts}}), flush=True)
"""
    try:
        res = exec_remote_py(session, pack_code, timeout=180, kernel_timeout=300, retries=3, capture=True)
        meta = None
        for line in res.stdout.splitlines():
            if line.startswith('PACK_META:'):
                meta = json.loads(line[len('PACK_META:'):])
                break
        if not meta or meta['count'] == 0:
            return True
        local_dir.mkdir(parents=True, exist_ok=True)
        combined = local_dir / f'{Path(remote_prefix).name}.tar'
        h = hashlib.sha256()
        with combined.open('wb') as out_f:
            for rpart in meta['parts']:
                lpart = local_dir / f'.tmp_{Path(rpart).name}'
                ok = False
                for _ in range(3):
                    dl = run_colab(['download', '-s', session, rpart, str(lpart)], check=False, timeout=240)
                    if dl.returncode == 0 and lpart.is_file() and lpart.stat().st_size > 0:
                        ok = True
                        break
                    time.sleep(5)
                if not ok:
                    combined.unlink(missing_ok=True)
                    return False
                data = lpart.read_bytes()
                h.update(data)
                out_f.write(data)
                lpart.unlink(missing_ok=True)
        if h.hexdigest() != meta['sha256']:
            combined.unlink(missing_ok=True)
            return False
        extract_to.mkdir(parents=True, exist_ok=True)
        with tarfile.open(combined, 'r') as tar:
            tar.extractall(extract_to)
        combined.unlink(missing_ok=True)
        try:
            exec_remote_py(session, f"from pathlib import Path\nfor p in {meta['parts']!r}: Path(p).unlink(missing_ok=True)\n", timeout=60, kernel_timeout=60, retries=1)
        except Exception:
            pass
        print(f"[sync-v3] Verified {Path(remote_prefix).name} ({meta['size_mb']} MB) -> {extract_to}", flush=True)
        return True
    except Exception as exc:
        print(f'[sync-v3] Warning: {exc}', flush=True)
        return False


def sync_v3_artifacts(session: str, local_out: Path, snaps: list[str], *, include_best: bool = False) -> bool:
    ok_all = True
    core_sel = """
files_to_pack = [
    p for p in sorted(src.rglob("*"))
    if p.is_file() and p.suffix not in (".safetensors", ".pt", ".bin")
    and p.name != "tokenizer.json" and "sft_merged" not in str(p)
]
"""
    if not _download_chunked_tar(session, core_sel, '/content/v3_sync_core', local_out, local_out):
        ok_all = False

    if not (local_out / 'stage1_sft/sft_adapter/adapter_model.safetensors').is_file():
        s1_sel = "d = src / 'stage1_sft' / 'sft_adapter'\nfiles_to_pack = sorted(p for p in d.rglob('*') if p.is_file()) if d.is_dir() else []\n"
        _download_chunked_tar(session, s1_sel, '/content/v3_sync_sft', local_out, local_out)

    for snap in snaps:
        if (local_out / 'stage2_gspo/adapter_snapshots' / snap / 'adapter_model.safetensors').is_file():
            continue
        sn_sel = f"d = src / 'stage2_gspo' / 'adapter_snapshots' / {snap!r}\nfiles_to_pack = sorted(p for p in d.rglob('*') if p.is_file() and p.name != 'tokenizer.json') if d.is_dir() else []\n"
        if not _download_chunked_tar(session, sn_sel, f'/content/v3_sync_{snap}', local_out, local_out):
            ok_all = False

    if include_best:
        for name in ('best_adapter', 'final_adapter'):
            b_sel = f"d = src / 'stage2_gspo' / {name!r}\nfiles_to_pack = sorted(p for p in d.rglob('*') if p.is_file()) if d.is_dir() else []\n"
            if not _download_chunked_tar(session, b_sel, f'/content/v3_sync_{name}', local_out, local_out):
                ok_all = False
    return ok_all


def build_remote_script_v3(*, max_steps: int, save_every: int) -> str:
    return f"""#!/usr/bin/env python3
import json, os, subprocess, sys, tarfile, time, traceback
from pathlib import Path

WORK = Path('/content/solaceai_v3_work')
MODELS = Path('/content/models_v3')
RUN = Path('/content/run_v3')
WORK.mkdir(parents=True, exist_ok=True)
RUN.mkdir(parents=True, exist_ok=True)
DONE = RUN / 'pipeline_done.json'
STAGE = RUN / 'pipeline_stage.json'

def set_stage(st, extra=None):
    p = {{'stage': st, 'ts': time.time(), **(extra or {{}})}}
    STAGE.write_text(json.dumps(p, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'[v3] === STAGE: {{st}} ===', flush=True)

def run_step(cmd, env):
    print('[v3] $', ' '.join(cmd), flush=True)
    subprocess.run(cmd, env=env, check=True)

def main():
    t0 = time.time()
    env = {{
        **os.environ,
        'PYTHONPATH': str(WORK),
        'TOKENIZERS_PARALLELISM': 'false',
        'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True',
        'PYTHONUNBUFFERED': '1',
    }}
    try:
        set_stage('setup')
        run_step(['nvidia-smi', '--query-gpu=name,memory.total,driver_version', '--format=csv'], env)
        run_step([sys.executable, '-m', 'pip', 'install', '-q', '--upgrade', 'peft', 'transformers', 'accelerate', 'bitsandbytes', 'safetensors', 'matplotlib'], env)
        with tarfile.open('/content/solaceai_v3_bundle.tar.gz', 'r:gz') as tar:
            tar.extractall(WORK)
        seed_run = WORK / 'seed_run'
        if seed_run.is_dir():
            import shutil
            for src_f in seed_run.rglob('*'):
                if src_f.is_file():
                    dst_f = RUN / src_f.relative_to(seed_run)
                    dst_f.parent.mkdir(parents=True, exist_ok=True)
                    if not dst_f.exists():
                        shutil.copy2(src_f, dst_f)
            print('[v3] Restored verified Stage 0/RFT seed_cache into /content/run_v3/', flush=True)

        prof = json.loads(subprocess.check_output([sys.executable, '-m', 'experiments.solace_v3.train_v3', 'profile'], env=env, text=True))
        (RUN / 'profile.json').write_text(json.dumps(prof, indent=2), encoding='utf-8')
        print('[v3] Profile:', prof, flush=True)

        set_stage('download_models')
        dl_out = subprocess.check_output([sys.executable, '-m', 'experiments.solace_v3.train_v3', 'download-models', '--models-dir', str(MODELS)], env=env, text=True)
        mpaths = json.loads(dl_out[dl_out.find('{{'):])
        (RUN / 'model_paths.json').write_text(json.dumps(mpaths, indent=2), encoding='utf-8')

        set_stage('calibrate')
        run_step([
            sys.executable, '-m', 'experiments.solace_v3.train_v3', 'calibrate',
            '--data-dir', str(WORK / 'v3_data'),
            '--skywork-dir', mpaths['skywork8b']['dir'],
            '--judge-dir', mpaths['judge8b']['dir'],
            '--output', str(RUN / 'calibration_v3.json'),
        ], env)

        set_stage('stage1_sft')
        run_step([
            sys.executable, '-m', 'experiments.solace_v3.train_v3', 'stage1-sft',
            '--data-dir', str(WORK / 'v3_data'),
            '--policy-dir', mpaths['policy']['dir'],
            '--skywork-dir', mpaths['skywork8b']['dir'],
            '--judge-dir', mpaths['judge8b']['dir'],
            '--calibration', str(RUN / 'calibration_v3.json'),
            '--run-dir', str(RUN / 'stage1_sft'),
        ], env)
        (RUN / 'stage1_done.flag').write_text('ok\\n', encoding='utf-8')
        s1_res = json.loads((RUN / 'stage1_sft' / 'sft_result.json').read_text(encoding='utf-8'))

        set_stage('stage2_gspo')
        s2_cmd = [
            sys.executable, '-m', 'experiments.solace_v3.train_v3', 'stage2-gspo',
            '--data-dir', str(WORK / 'v3_data'),
            '--sft-merged', s1_res['stage2_start_dir'],
            '--skywork-dir', mpaths['skywork8b']['dir'],
            '--judge-dir', mpaths['judge8b']['dir'],
            '--calibration', str(RUN / 'calibration_v3.json'),
            '--run-dir', str(RUN / 'stage2_gspo'),
            '--max-steps', str({int(max_steps)}),
            '--save-every', str({int(save_every)}),
        ]
        if not s1_res.get('stage2_base_is_sft', True):
            s2_cmd.append('--direct-from-base')
        run_step(s2_cmd, env)

        set_stage('done')
        DONE.write_text(json.dumps({{'status': 'ok', 'elapsed_sec': round(time.time() - t0, 1)}}, indent=2), encoding='utf-8')
    except Exception as exc:
        tb = traceback.format_exc()
        print(tb, flush=True)
        set_stage('failed', {{'error': str(exc)}})
        DONE.write_text(json.dumps({{'status': 'error', 'error': str(exc), 'traceback': tb[-4000:], 'elapsed_sec': round(time.time() - t0, 1)}}, indent=2), encoding='utf-8')
        sys.exit(1)

if __name__ == '__main__':
    main()
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session', default='solace_v3')
    parser.add_argument('--gpu', default='A100', choices=['A100', 'L4'])
    parser.add_argument('--max-steps', type=int, default=120)
    parser.add_argument('--save-every', type=int, default=20)
    parser.add_argument('--max-hours', type=float, default=3.2)
    parser.add_argument('--poll-seconds', type=int, default=45)
    parser.add_argument('--reuse-session', action='store_true', default=False)
    parser.add_argument('--keep-on-error', action='store_true', default=False)
    parser.add_argument('--wait-for-gpu', action='store_true', default=False)
    parser.add_argument('--max-assign-minutes', type=int, default=120)
    parser.add_argument('--local-out', type=Path, default=DEFAULT_LOCAL_OUT)
    args = parser.parse_args()

    bundle = create_bundle(DEFAULT_BUNDLE)
    args.local_out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    deadline = t0 + args.max_hours * 3600.0
    session_created = False
    run_succeeded = False
    last_snaps: list[str] = []

    def _on_sig(signum, _):
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)

    run_colab(['usage'], check=False)
    if not args.reuse_session:
        run_colab(['stop', '-s', args.session], check=False)

    try:
        if args.reuse_session:
            session_created = True
            print(f'[colab-v3] Reusing already-assigned session={args.session}', flush=True)
        else:
            assign_t0 = time.time()
            round_idx = 0
            while True:
                round_idx += 1
                for gpu_try in ([args.gpu, 'L4'] if args.gpu == 'A100' else [args.gpu]):
                    new_args = ['new', '-s', args.session, '--gpu', gpu_try]
                    if gpu_try == 'A100':
                        new_args.append('--high-mem')
                    try:
                        res = run_colab(new_args, check=False, timeout=90)
                        if res.returncode == 0:
                            session_created = True
                            break
                    except subprocess.TimeoutExpired:
                        print(f'[colab-v3] {gpu_try} assign timed out (round {round_idx}); checking & stopping partial session...', flush=True)
                        run_colab(['stop', '-s', args.session], check=False, timeout=30)
                    print(f'[colab-v3] {gpu_try} unavailable (round {round_idx})...', flush=True)
                    time.sleep(5)
                if session_created:
                    break
                elapsed_min = (time.time() - assign_t0) / 60.0
                if args.wait_for_gpu:
                    if elapsed_min >= args.max_assign_minutes:
                        raise RuntimeError(f'Timed out waiting for Colab GPU after {args.max_assign_minutes} minutes')
                    print(f'[colab-v3] No GPU available yet ({elapsed_min:.1f}/{args.max_assign_minutes}m); sleeping 45s before next probe...', flush=True)
                    time.sleep(45)
                else:
                    if round_idx >= 3:
                        raise RuntimeError('Failed to provision Colab A100 or L4 VM after 3 staggered probes')
                    print(f'[colab-v3] Waiting 30s before staggered GPU probe round {round_idx + 1}/3...', flush=True)
                    time.sleep(30)

        run_colab(['upload', '-s', args.session, str(bundle), '/content/solaceai_v3_bundle.tar.gz'], check=True, timeout=240)
        runner_txt = build_remote_script_v3(max_steps=args.max_steps, save_every=args.save_every)
        with tempfile.NamedTemporaryFile('w', suffix='.py', delete=False, encoding='utf-8') as tf:
            tf.write(runner_txt)
            lrunner = Path(tf.name)
        try:
            run_colab(['upload', '-s', args.session, str(lrunner), '/content/solaceai_v3_runner.py'], check=True, timeout=120)
        finally:
            lrunner.unlink(missing_ok=True)

        launch_py = r"""
import subprocess, sys
from pathlib import Path
Path('/content/run_v3').mkdir(parents=True, exist_ok=True)
Path('/content/run_v3/pipeline_done.json').unlink(missing_ok=True)
log_f = open('/content/run_v3/pipeline.log', 'wb', buffering=0)
proc = subprocess.Popen([sys.executable, '-u', '/content/solaceai_v3_runner.py'], stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True)
Path('/content/run_v3/pipeline.pid').write_text(str(proc.pid), encoding='utf-8')
print(f'LAUNCHED_PID={proc.pid}', flush=True)
"""
        exec_remote_py(args.session, launch_py, timeout=120, kernel_timeout=180, retries=4)
        print('[colab-v3] Detached v3 pipeline started! Polling...', flush=True)

        offset = 0
        synced_s1 = False
        synced_snaps: set[str] = set()
        errs = 0
        while True:
            if (deadline - time.time()) / 60.0 < 10.0:
                print('[colab-v3] Wall-clock deadline approaching; stopping...', flush=True)
                run_succeeded = True
                break
            poll_py = f"""
import json, os
from pathlib import Path
lp = Path('/content/run_v3/pipeline.log')
pp = Path('/content/run_v3/pipeline.pid')
dp = Path('/content/run_v3/pipeline_done.json')
sd = Path('/content/run_v3/stage2_gspo/adapter_snapshots')
snaps = sorted(p.name for p in sd.glob('step_*')) if sd.is_dir() else []
pid = int(pp.read_text().strip()) if pp.exists() else -1
alive = False
if pid > 0:
    try: os.kill(pid, 0); alive = True
    except ProcessLookupError: alive = False
chunk = ''
off = {offset}
if lp.exists() and lp.stat().st_size > off:
    with lp.open('rb') as f:
        f.seek(off)
        raw = f.read(65536)
    off += len(raw)
    chunk = raw.decode('utf-8', errors='replace')
print('POLL:' + json.dumps({{'alive': alive, 'done': json.loads(dp.read_text()) if dp.exists() else None, 's1': Path('/content/run_v3/stage1_done.flag').exists(), 'snaps': snaps, 'off': off, 'chunk': chunk}}, ensure_ascii=False))
"""
            try:
                r = exec_remote_py(args.session, poll_py, timeout=120, kernel_timeout=180, retries=3, capture=True)
                errs = 0
            except Exception as exc:
                errs += 1
                print(f'[colab-v3] poll err {errs}/6: {exc}', flush=True)
                if errs >= 6:
                    raise
                time.sleep(args.poll_seconds)
                continue
            pl = None
            for line in r.stdout.splitlines():
                if line.startswith('POLL:'):
                    pl = json.loads(line[5:])
                    break
            if pl is None:
                time.sleep(args.poll_seconds)
                continue
            offset = pl['off']
            if pl['chunk']:
                sys.stdout.write(pl['chunk'])
                sys.stdout.flush()
            last_snaps = list(pl['snaps'])
            if pl['s1'] and not synced_s1:
                sync_v3_artifacts(args.session, args.local_out, last_snaps)
                synced_s1 = True
            new_snaps = [s for s in last_snaps if s not in synced_snaps]
            if new_snaps:
                sync_v3_artifacts(args.session, args.local_out, new_snaps)
                synced_snaps.update(new_snaps)
            if pl['done'] is not None:
                if pl['done'].get('status') != 'ok':
                    raise RuntimeError(f"Remote failed: {pl['done'].get('error')}")
                run_succeeded = True
                break
            if not pl['alive']:
                raise RuntimeError('Remote process exited unexpectedly')
            time.sleep(args.poll_seconds)
    finally:
        if session_created:
            print('[colab-v3] Final sync...', flush=True)
            sync_v3_artifacts(args.session, args.local_out, last_snaps, include_best=True)
            if args.keep_on_error and not run_succeeded:
                print(f"[colab-v3] Remote/poll error with --keep-on-error: keeping session '{args.session}' alive for hotfix + --reuse-session!", flush=True)
                run_colab(['usage'], check=False)
            else:
                print('[colab-v3] Unconditional shutdown...', flush=True)
                run_colab(['stop', '-s', args.session], check=False)
                run_colab(['usage'], check=False)


if __name__ == '__main__':
    main()
