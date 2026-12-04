# PERM remote deployment module

Implemented `experiments/qwen3_bonus/perm_remote.py` and `tests/test_perm_remote.py`. No remote connection, GPU operation, model loading, paid operation, old GDPO edit, or production configuration edit was performed.

## APIs

- `build_bundle(destination: Path, *, experiment_root: Path = ROOT) -> dict`: exclusive-create immutable gzip tar; source Python, PERM/GDPO tests, requirements locks, root Markdown, PERM frozen data, inherited GDPO source data and reviewed calibration, PERM preflight JSON. CPU calibration JSON is remapped under `local-evidence/` with a warning README. Returns archive path, SHA256, member hashes, compressed bytes. Rejects symlinks, individual files over 2 MiB, selected content over 64 MiB.
- `safe_extract(archive: Path, root: Path) -> dict`: scans and verifies every member before any extraction. Rejects traversal, absolute/noncanonical paths, duplicate/reserved-manifest collisions, nonregular members, symlink ancestors, oversized content, mismatched full membership and SHA256. Does not call tar extractall.
- `deploy(bundle, host, port, control_path=None) -> dict`: validates through existing GDPO `ssh_prefix`; checked argument-list subprocess calls; creates only `/root/solace-perm-20261024`, uploads archive, verifies archive digest and complete manifest remotely, then writes contents. Creates explicit `artifacts/models/base` and `reward` symlinks to the existing model source; prepares PERM `models/reward-1.7b`. Returns manifest, archive digest, verified count, and `gpu_training_started=false`.
- `collection_allowed(path, root) -> bool`: bounded regular files, no symlink ancestors; excludes model/base/reward dirs, checkpoints, FSDP, optimizers and secret-like filenames. Adapter weights allowed only at `adapter_snapshots/**/adapter_model.safetensors`; adapter config and README also permitted. Adapter per-file cap 100 MiB, ordinary evidence cap 2 MiB.
- `collect(host, port, destination, control_path=None) -> dict`: server validates the selected set against a 500 MiB total before starting its archive stream; exclusive-create local receipt archive, removes partial archive on command failure, returns path and SHA256.
- CLI: `python -m experiments.qwen3_bonus.perm_remote {bundle,deploy,collect} --archive PATH [--host HOST --port PORT --control-path PATH --receipt PATH]`. Bundle never connects remotely. Deploy never starts training.

## Validation

Initial tests failed on missing `perm_remote` import before implementation (TDD red). Final command: `python -m pytest experiments/qwen3_bonus/tests/test_perm_remote.py -q`: **13 passed in 0.03s**. Cases cover real manifest roundtrip and immutable archive, CPU evidence labeling, traversal, duplicate names, extra/missing members, corrupt hashes, manifest collision, symlink ancestors, symlink tar member, size cap, checked SSH construction without network, invalid host, collection eligibility and total limit script.

Real source/data build in a temporary local directory succeeded: **94 payload members, 1,477,451 compressed bytes**. Temporary archive removed automatically. Actual count and size will change as other authorized task modules are written. No deployment or collection integration test was run; parent owns actual SSH.
