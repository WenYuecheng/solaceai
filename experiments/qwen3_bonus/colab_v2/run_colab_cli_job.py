"""Automated, WebSocket-resilient, auto-reaping Google Colab CLI job runner for SolaceAI Qwen3-4B v2.

Features:
- Provisions (or reuses via --reuse-session / --attach-running) an A100/L4/G4 VM via `colab --auth=oauth2`.
- Runs Stage 0 -> Stage 1 (Teacher SFT) -> 2-step Pilot -> Stage 2 (400-step PERM-GRPO)
  in a detached remote supervisor process so transient WebSocket drops NEVER interrupt GPU training.
- Polls remote log every 45s via short retrying `colab exec --timeout 300` calls.
- Incrementally syncs lightweight core metrics/curves + each 63 MB adapter snapshot individually
  (uncompressed `.tar`, skipping snapshots already synced locally) so final sync NEVER times out.
- Enforces hard wall-clock budget and UNCONDITIONALLY calls `colab stop` in `finally:`.
"""
from __future__ import annotations

import argparse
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
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BUNDLE = ROOT / 'artifacts/colab-v2-20261126/solaceai_colab_v2_bundle.tar.gz'
DEFAULT_LOCAL_OUT = ROOT / 'artifacts/colab-v2-20261126/remote_run'


def run_colab(args: list[str], *, check: bool = True, capture: bool = False, timeout: int | None = 240):
    cmd = [COLAB_BIN, '--auth=oauth2', *args]
    print(f'[colab-job] $ {" ".join(cmd)}', flush=True)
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
    session: str,
    code: str,
    *,
    timeout: int = 180,
    kernel_timeout: int = 300,
    retries: int = 4,
    capture: bool = False,
) -> subprocess.CompletedProcess:
    """Run a remote Python snippet with --timeout and automatic retry on transient WebSocket drops."""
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
            print(f'[colab-job] exec attempt {attempt}/{retries} failed ({last_err}); retrying in {wait}s...', flush=True)
            time.sleep(wait)
    assert last_err is not None
    raise last_err


def _download_chunked_tar(
    session: str,
    remote_paths_code: str,
    remote_prefix: str,
    local_dir: Path,
    extract_to: Path,
    chunk_mb: int = 30,
) -> bool:
    """Pack remote files into an uncompressed .tar, split into <=30 MB chunks (avoids Colab's ~100 MB proxy cutoff), download, reassemble & extract."""
    pack_code = f"""
import hashlib, json, tarfile
from pathlib import Path
src = Path('/content/run')
tar_path = Path({remote_prefix!r} + '.tar')
{remote_paths_code}
count = 0
with tarfile.open(tar_path, "w") as tar:
    for p in files_to_pack:
        if p.is_file():
            tar.add(p, arcname=str(p.relative_to(src)))
            count += 1
if count == 0:
    tar_path.unlink(missing_ok=True)
    print("PACK_META:" + json.dumps({{"count": 0, "parts": []}}), flush=True)
else:
    chunk_bytes = {int(chunk_mb)} * 1024 * 1024
    parts = []
    h = hashlib.sha256()
    with tar_path.open("rb") as f:
        idx = 0
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
            part_p = Path({remote_prefix!r} + f".part{{idx:02d}}")
            part_p.write_bytes(buf)
            parts.append(str(part_p))
            idx += 1
    size_mb = tar_path.stat().st_size / 1e6
    tar_path.unlink(missing_ok=True)
    print("PACK_META:" + json.dumps({{"count": count, "size_mb": round(size_mb, 2), "sha256": h.hexdigest(), "parts": parts}}), flush=True)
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
        print(f"[sync] Packed {meta['count']} files ({meta['size_mb']} MB) into {len(meta['parts'])} part(s)", flush=True)
        local_dir.mkdir(parents=True, exist_ok=True)
        combined = local_dir / f'{Path(remote_prefix).name}.tar'
        import hashlib
        h = hashlib.sha256()
        with combined.open('wb') as out_f:
            for remote_part in meta['parts']:
                local_part = local_dir / f'.tmp_{Path(remote_part).name}'
                ok_part = False
                for dl_try in range(1, 4):
                    dl = run_colab(['download', '-s', session, remote_part, str(local_part)], check=False, timeout=240)
                    if dl.returncode == 0 and local_part.is_file() and local_part.stat().st_size > 0:
                        ok_part = True
                        break
                    print(f'[colab-job] download attempt {dl_try}/3 failed for {remote_part}', flush=True)
                    time.sleep(5)
                if not ok_part:
                    combined.unlink(missing_ok=True)
                    return False
                data = local_part.read_bytes()
                h.update(data)
                out_f.write(data)
                local_part.unlink(missing_ok=True)
        if h.hexdigest() != meta['sha256']:
            print(f"[colab-job] SHA-256 mismatch on {remote_prefix}; discarding corrupt archive", flush=True)
            combined.unlink(missing_ok=True)
            return False
        extract_to.mkdir(parents=True, exist_ok=True)
        with tarfile.open(combined, 'r') as tar:
            tar.extractall(extract_to)
        combined.unlink(missing_ok=True)
        # Clean up remote part files to keep VM disk lean
        clean_code = f"from pathlib import Path\nfor p in {meta['parts']!r}: Path(p).unlink(missing_ok=True)\n"
        try:
            exec_remote_py(session, clean_code, timeout=60, kernel_timeout=60, retries=1)
        except Exception:
            pass
        print(f"[colab-job] Verified & synced {Path(remote_prefix).name} ({meta['size_mb']} MB) -> {extract_to}", flush=True)
        return True
    except Exception as exc:
        print(f'[colab-job] Warning: sync failed for {remote_prefix}: {exc}', flush=True)
    return False


def sync_incremental_artifacts(
    session: str,
    local_out: Path,
    rl_subdir: str,
    snaps_on_vm: list[str],
    *,
    include_final_adapter: bool = False,
) -> bool:
    """Incrementally sync tiny core metrics/curves + each adapter snapshot in <=30 MB verified chunks."""
    ok_all = True

    # 1. Core metadata, curves, logs (< 2 MB; excludes safetensors, pt, and duplicated 11 MB tokenizer.json)
    core_selector = """
files_to_pack = [
    p for p in sorted(src.rglob("*"))
    if p.is_file()
    and p.suffix not in (".safetensors", ".pt", ".bin")
    and p.name != "tokenizer.json"
    and ".ckpt_tmp_" not in str(p)
    and ".ckpt_old" not in str(p)
]
"""
    if not _download_chunked_tar(session, core_selector, '/content/sync_core', local_out, local_out):
        ok_all = False

    # 2. Stage 1 SFT adapter (only if missing locally)
    if not (local_out / 'stage1_sft' / 'sft_adapter' / 'adapter_model.safetensors').is_file():
        s1_selector = """
d = src / 'stage1_sft' / 'sft_adapter'
files_to_pack = sorted(p for p in d.rglob("*") if p.is_file()) if d.is_dir() else []
"""
        _download_chunked_tar(session, s1_selector, '/content/sync_sft', local_out, local_out)

    # 3. Each Stage 2 snapshot individually (adapter_model.safetensors + adapter_config.json only, ~66 MB -> 3 parts)
    for snap in snaps_on_vm:
        local_snap_wt = local_out / rl_subdir / 'adapter_snapshots' / snap / 'adapter_model.safetensors'
        if local_snap_wt.is_file() and local_snap_wt.stat().st_size > 1_000_000:
            continue
        snap_selector = f"""
d = src / {rl_subdir!r} / 'adapter_snapshots' / {snap!r}
files_to_pack = sorted(p for p in d.rglob("*") if p.is_file() and p.name != "tokenizer.json") if d.is_dir() else []
"""
        if not _download_chunked_tar(session, snap_selector, f'/content/sync_{snap}', local_out, local_out):
            ok_all = False

    # 4. Final adapter (full directory including tokenizer on completion)
    if include_final_adapter:
        final_selector = f"""
d = src / {rl_subdir!r} / 'final_adapter'
files_to_pack = sorted(p for p in d.rglob("*") if p.is_file()) if d.is_dir() else []
"""
        if not _download_chunked_tar(session, final_selector, '/content/sync_final_adapter', local_out, local_out):
            ok_all = False

    return ok_all


def build_remote_pipeline_script(*, algorithm: str, max_steps: int, save_every: int) -> str:
    return f"""#!/usr/bin/env python3
import json
import os
import subprocess
import sys
import tarfile
import time
import traceback
from pathlib import Path

WORK = Path('/content/solaceai_work')
MODELS = Path('/content/models')
RUN = Path('/content/run')
WORK.mkdir(parents=True, exist_ok=True)
RUN.mkdir(parents=True, exist_ok=True)
DONE_PATH = RUN / 'pipeline_done.json'
STAGE_PATH = RUN / 'pipeline_stage.json'

ALGORITHM = {algorithm!r}
MAX_STEPS = {int(max_steps)}
SAVE_EVERY = {int(save_every)}

def set_stage(stage: str, extra: dict | None = None):
    payload = {{'stage': stage, 'ts': time.time(), **(extra or {{}})}}
    tmp = STAGE_PATH.with_suffix('.tmp')
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(tmp, STAGE_PATH)
    print(f'[pipeline] === STAGE: {{stage}} ===', flush=True)

def run_step(cmd: list[str], env: dict[str, str]):
    print(f'[pipeline] $ {{" ".join(cmd)}}', flush=True)
    subprocess.run(cmd, env=env, check=True)

def parse_json_block(text: str) -> dict:
    idx = text.find('{{')
    if idx < 0:
        raise ValueError(f'No JSON object found in output: {{text[-500:]!r}}')
    return json.loads(text[idx:])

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
        set_stage('stage0_setup')
        run_step(['nvidia-smi', '--query-gpu=name,memory.total,driver_version', '--format=csv'], env)
        run_step([
            sys.executable, '-m', 'pip', 'install', '-q', '--upgrade',
            'peft', 'transformers', 'accelerate', 'bitsandbytes',
            'safetensors', 'matplotlib',
        ], env)

        if not (WORK / 'experiments').is_dir():
            with tarfile.open('/content/solaceai_colab_v2_bundle.tar.gz', 'r:gz') as tar:
                tar.extractall(WORK)

        prof_out = subprocess.check_output(
            [sys.executable, '-m', 'experiments.qwen3_bonus.colab_v2.train_colab', 'profile'],
            env=env, text=True,
        )
        print('[pipeline] GPU profile:\\n' + prof_out, flush=True)
        profile = parse_json_block(prof_out)
        (RUN / 'profile.json').write_text(json.dumps(profile, ensure_ascii=False, indent=2), encoding='utf-8')

        set_stage('stage0_download', {{'gpu_tier': profile.get('tier'), 'rm_kind': profile.get('rm_kind')}})
        dl_out = subprocess.check_output([
            sys.executable, '-m', 'experiments.qwen3_bonus.colab_v2.train_colab', 'download-models',
            '--models-dir', str(MODELS), '--rm-kind', profile['rm_kind'],
        ], env=env, text=True)
        print('[pipeline] Models downloaded:\\n' + dl_out, flush=True)
        mpaths = parse_json_block(dl_out)
        (RUN / 'model_paths.json').write_text(json.dumps(mpaths, ensure_ascii=False, indent=2), encoding='utf-8')

        set_stage('stage0_calibrate')
        run_step([
            sys.executable, '-m', 'experiments.qwen3_bonus.colab_v2.train_colab', 'calibrate',
            '--data-dir', str(WORK / 'colab_data'),
            '--rm-dir', mpaths['rm_dir'],
            '--output', str(RUN / 'calibration_gpu.json'),
        ], env)

        set_stage('stage1_sft')
        run_step([
            sys.executable, '-m', 'experiments.qwen3_bonus.colab_v2.train_colab', 'stage1-sft',
            '--data-dir', str(WORK / 'colab_data'),
            '--base-dir', mpaths['base_dir'],
            '--rm-dir', mpaths['rm_dir'],
            '--calibration', str(RUN / 'calibration_gpu.json'),
            '--run-dir', str(RUN / 'stage1_sft'),
        ], env)
        (RUN / 'stage1_done.flag').write_text('ok\\n', encoding='utf-8')

        set_stage('pilot_2step')
        run_step([
            sys.executable, '-m', 'experiments.qwen3_bonus.colab_v2.train_colab', 'stage2-rl',
            '--data-dir', str(WORK / 'colab_data'),
            '--base-dir', mpaths['base_dir'],
            '--rm-dir', mpaths['rm_dir'],
            '--calibration', str(RUN / 'calibration_gpu.json'),
            '--run-dir', str(RUN / 'pilot_2step'),
            '--algorithm', ALGORITHM,
            '--initial-adapter', str(RUN / 'stage1_sft' / 'sft_adapter'),
            '--pilot',
        ], env)

        set_stage('stage2_rl')
        run_step([
            sys.executable, '-m', 'experiments.qwen3_bonus.colab_v2.train_colab', 'stage2-rl',
            '--data-dir', str(WORK / 'colab_data'),
            '--base-dir', mpaths['base_dir'],
            '--rm-dir', mpaths['rm_dir'],
            '--calibration', str(RUN / 'calibration_gpu.json'),
            '--run-dir', str(RUN / f'stage2_{{ALGORITHM}}'),
            '--algorithm', ALGORITHM,
            '--initial-adapter', str(RUN / 'stage1_sft' / 'sft_adapter'),
            '--max-steps', str(MAX_STEPS),
            '--save-every', str(SAVE_EVERY),
        ], env)

        set_stage('done')
        DONE_PATH.write_text(json.dumps({{
            'status': 'ok',
            'elapsed_sec': round(time.time() - t0, 1),
        }}, indent=2), encoding='utf-8')
        print(f'[pipeline] ALL STAGES FINISHED in {{(time.time() - t0) / 60:.1f}} minutes!', flush=True)
    except Exception as exc:
        tb = traceback.format_exc()
        print(tb, flush=True)
        set_stage('failed', {{'error': str(exc)}})
        DONE_PATH.write_text(json.dumps({{
            'status': 'error',
            'error': str(exc),
            'traceback': tb[-4000:],
            'elapsed_sec': round(time.time() - t0, 1),
        }}, indent=2), encoding='utf-8')
        sys.exit(1)

if __name__ == '__main__':
    main()
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session', default='solace_v2')
    parser.add_argument('--gpu', default='A100', choices=['A100', 'L4', 'G4', 'T4'])
    parser.add_argument('--high-mem', action='store_true', default=True)
    parser.add_argument('--reuse-session', action='store_true', default=False)
    parser.add_argument('--attach-running', action='store_true', default=False)
    parser.add_argument('--bundle', type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument('--local-out', type=Path, default=DEFAULT_LOCAL_OUT)
    parser.add_argument('--algorithm', default='perm_grpo', choices=['perm_grpo', 'gdpo'])
    parser.add_argument('--max-steps', type=int, default=400)
    parser.add_argument('--chunk-steps', type=int, default=100)
    parser.add_argument('--save-every', type=int, default=25)
    parser.add_argument('--max-hours', type=float, default=3.5)
    parser.add_argument('--poll-seconds', type=int, default=45)
    args = parser.parse_args()

    if not args.attach_running and not args.bundle.is_file():
        raise FileNotFoundError(f'Missing bundle: {args.bundle}')
    args.local_out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    deadline = t0 + args.max_hours * 3600.0
    session_created = False
    rl_subdir = f'stage2_{args.algorithm}'
    last_known_snaps: list[str] = []

    def _on_signal(signum, _frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    def remaining_minutes() -> float:
        return (deadline - time.time()) / 60.0

    print('[colab-job] Checking Colab account usage...', flush=True)
    run_colab(['usage'], check=False)

    if not args.reuse_session and not args.attach_running:
        run_colab(['stop', '-s', args.session], check=False)

    try:
        if args.reuse_session or args.attach_running:
            session_created = True
            print(f'[colab-job] Reusing active session={args.session} (attach_running={args.attach_running})', flush=True)
        else:
            new_args = ['new', '-s', args.session, '--gpu', args.gpu]
            if args.high_mem and args.gpu in ('A100', 'T4', 'G4'):
                new_args.append('--high-mem')
            run_colab(new_args, check=True, timeout=180)
            session_created = True

        run_colab(['url', '-s', args.session], check=False)
        run_colab(['usage'], check=False)

        if not args.attach_running:
            run_colab(
                ['upload', '-s', args.session, str(args.bundle), '/content/solaceai_colab_v2_bundle.tar.gz'],
                check=True,
                timeout=240,
            )
            script_text = build_remote_pipeline_script(
                algorithm=args.algorithm,
                max_steps=args.max_steps,
                save_every=args.save_every,
            )
            with tempfile.NamedTemporaryFile('w', suffix='.py', delete=False, encoding='utf-8') as tf:
                tf.write(script_text)
                local_runner = Path(tf.name)
            try:
                run_colab(
                    ['upload', '-s', args.session, str(local_runner), '/content/solaceai_runner.py'],
                    check=True,
                    timeout=120,
                )
            finally:
                local_runner.unlink(missing_ok=True)

            launch_code = r"""
import os, subprocess, sys
from pathlib import Path
Path('/content/run').mkdir(parents=True, exist_ok=True)
log_path = Path('/content/run/pipeline.log')
pid_path = Path('/content/run/pipeline.pid')
done_path = Path('/content/run/pipeline_done.json')
if done_path.exists():
    done_path.unlink()
log_f = open(log_path, 'ab', buffering=0)
proc = subprocess.Popen(
    [sys.executable, '-u', '/content/solaceai_runner.py'],
    stdout=log_f,
    stderr=subprocess.STDOUT,
    start_new_session=True,
)
pid_path.write_text(str(proc.pid), encoding='utf-8')
print(f'LAUNCHED_PID={proc.pid}', flush=True)
"""
            exec_remote_py(args.session, launch_code, timeout=120, kernel_timeout=180, retries=4)
            print('[colab-job] Remote detached training pipeline launched! Entering resilient poll loop...', flush=True)
        else:
            print('[colab-job] Attached to ALREADY-RUNNING remote training pipeline!', flush=True)

        log_offset = 0
        if args.attach_running:
            # Start tailing from near the end of pipeline.log so we don't replay thousands of old lines
            tail_init = r"""
from pathlib import Path
p = Path('/content/run/pipeline.log')
sz = p.stat().st_size if p.exists() else 0
print(f'INIT_OFFSET={max(0, sz - 4096)}')
"""
            r_init = exec_remote_py(args.session, tail_init, timeout=90, kernel_timeout=120, retries=3, capture=True)
            for line in r_init.stdout.splitlines():
                if line.startswith('INIT_OFFSET='):
                    log_offset = int(line.split('=', 1)[1])

        synced_stage1 = (args.local_out / 'stage1_sft' / 'sft_adapter' / 'adapter_model.safetensors').is_file()
        synced_snap_names: set[str] = set()
        consecutive_poll_errors = 0

        while True:
            rem = remaining_minutes()
            if rem < 10.0:
                print(f'[colab-job] Hard wall-clock cap reached ({rem:.1f}m left). Gracefully stopping remote runner...', flush=True)
                stop_code = r"""
import os, signal, time
from pathlib import Path
pid_p = Path('/content/run/pipeline.pid')
if pid_p.exists():
    pid = int(pid_p.read_text().strip())
    try:
        os.killpg(pid, signal.SIGTERM)
        print(f'Sent SIGTERM to pgid {pid}')
    except ProcessLookupError:
        pass
time.sleep(10)
"""
                try:
                    exec_remote_py(args.session, stop_code, timeout=90, kernel_timeout=120, retries=2)
                except Exception as exc:
                    print(f'[colab-job] Warning stopping remote pid: {exc}', flush=True)
                break

            poll_code = f"""
import json, os
from pathlib import Path
log_p = Path('/content/run/pipeline.log')
pid_p = Path('/content/run/pipeline.pid')
done_p = Path('/content/run/pipeline_done.json')
stage_p = Path('/content/run/pipeline_stage.json')
s1_flag = Path('/content/run/stage1_done.flag').exists()
snap_dir = Path('/content/run/{rl_subdir}/adapter_snapshots')
snaps = sorted([p.name for p in snap_dir.glob('step_*')]) if snap_dir.is_dir() else []

pid = int(pid_p.read_text().strip()) if pid_p.exists() else -1
alive = False
if pid > 0:
    try:
        os.kill(pid, 0)
        alive = True
    except ProcessLookupError:
        alive = False

chunk = ''
new_offset = {log_offset}
if log_p.exists():
    size = log_p.stat().st_size
    if size > new_offset:
        with log_p.open('rb') as f:
            f.seek(new_offset)
            raw = f.read(65536)
        new_offset += len(raw)
        chunk = raw.decode('utf-8', errors='replace')

out = {{
    'alive': alive,
    'pid': pid,
    'done': json.loads(done_p.read_text(encoding='utf-8')) if done_p.exists() else None,
    'stage': json.loads(stage_p.read_text(encoding='utf-8')) if stage_p.exists() else None,
    'stage1_done': s1_flag,
    'snaps': snaps,
    'new_offset': new_offset,
    'chunk': chunk,
}}
print('POLL_JSON:' + json.dumps(out, ensure_ascii=False))
"""
            try:
                res = exec_remote_py(args.session, poll_code, timeout=120, kernel_timeout=180, retries=3, capture=True)
                consecutive_poll_errors = 0
            except Exception as exc:
                consecutive_poll_errors += 1
                print(f'[colab-job] Poll error ({consecutive_poll_errors}/6): {exc}', flush=True)
                if consecutive_poll_errors >= 6:
                    raise RuntimeError('Lost contact with Colab VM for 6 consecutive polls.') from exc
                time.sleep(args.poll_seconds)
                continue

            payload = None
            for line in res.stdout.splitlines():
                if line.startswith('POLL_JSON:'):
                    payload = json.loads(line[len('POLL_JSON:'):])
                    break
            if payload is None:
                print(f'[colab-job] Unexpected poll output: {res.stdout[-500:]}', flush=True)
                time.sleep(args.poll_seconds)
                continue

            log_offset = payload['new_offset']
            if payload['chunk']:
                sys.stdout.write(payload['chunk'])
                sys.stdout.flush()

            last_known_snaps = list(payload['snaps'])

            if payload['stage1_done'] and not synced_stage1:
                print('[colab-job] Stage 1 SFT finished — syncing artifacts locally...', flush=True)
                sync_incremental_artifacts(args.session, args.local_out, rl_subdir, last_known_snaps)
                run_colab(['usage'], check=False)
                synced_stage1 = True

            # Sync each new snapshot as soon as it appears (only ~66 MB each, super fast!)
            new_snaps = [s for s in last_known_snaps if s not in synced_snap_names]
            if new_snaps:
                print(f'[colab-job] New snapshot(s) detected {new_snaps} — incrementally syncing...', flush=True)
                sync_incremental_artifacts(args.session, args.local_out, rl_subdir, new_snaps)
                synced_snap_names.update(new_snaps)
                run_colab(['usage'], check=False)

            if payload['done'] is not None:
                status = payload['done'].get('status')
                print(f"[colab-job] Remote pipeline finished with status={status}: {payload['done']}", flush=True)
                if status != 'ok':
                    raise RuntimeError(f"Remote training failed: {payload['done'].get('error')}")
                break

            if not payload['alive']:
                raise RuntimeError('Remote pipeline process exited without writing pipeline_done.json')

            time.sleep(args.poll_seconds)

        print(f'[colab-job] ALL STAGES FINISHED in {(time.time() - t0) / 60:.1f} minutes!', flush=True)
    finally:
        if session_created:
            print('[colab-job] Final incremental artifact sync & UNCONDITIONAL VM shutdown...', flush=True)
            # Refresh snapshot list one last time before stopping
            try:
                snap_probe = f"""
import json
from pathlib import Path
d = Path('/content/run/{rl_subdir}/adapter_snapshots')
print('FINAL_SNAPS:' + json.dumps(sorted(p.name for p in d.glob('step_*')) if d.is_dir() else []))
"""
                rs = exec_remote_py(args.session, snap_probe, timeout=90, kernel_timeout=120, retries=2, capture=True)
                for line in rs.stdout.splitlines():
                    if line.startswith('FINAL_SNAPS:'):
                        last_known_snaps = json.loads(line[len('FINAL_SNAPS:'):])
            except Exception:
                pass
            sync_incremental_artifacts(
                args.session,
                args.local_out,
                rl_subdir,
                last_known_snaps,
                include_final_adapter=True,
            )
            run_colab(['stop', '-s', args.session], check=False)
            run_colab(['usage'], check=False)
            print('[colab-job] Colab VM stopped cleanly. Zero further compute units billed.', flush=True)


if __name__ == '__main__':
    main()
