# Final integration fixes

All six reviewed preparation findings are addressed in code and CPU fixture tests. No GPU, SSH, download, API call, paid training, or shutdown was executed by this fix owner. Target memory eligibility and trained quality remain unmeasured until the supervised target run.

## Executable preparation path

`perm_launch` now defaults to automatic target preparation when `--selection` is omitted. Repeat `--reward-candidate` exactly twice, in pinned 1.7B then pinned 0.6B order. Defaults are `artifacts/perm-grpo-20261024/models/reward-1.7b` and existing `artifacts/models/reward`, relative to the experiment directory. It verifies full target base inventory, frozen data, portable actual inference receipt, both candidate inventories, platform shutdown and live billing gates before starting the single existing watchdog. The provisional manifest records data, code, candidate identities and `completed=false`.

The native worker samples baseline memory, initializes its Actor/Reference/rollout pool once, samples initialized memory, then runs isolated sequential target CPU calibration children with two CPU threads. It freezes the selected model and its calibration/resource fingerprints before loading the reward manager and calling fit on those same workers. Checkpoint identity references the updated manifest identity. Resumed selected runs do not repeat reward preparation. The watchdog retains its original total allowance, first-two-step/setup gate and release reserve.

Pre-load memory uses twice the actual FP32 tensor bytes (derived from safetensors shapes, covering parameters and conversion overlap) plus 512 MiB tokenizer/activation transient. Admission also requires 20% of effective host/cgroup memory to remain reserved. This is an explicit conservative bound, not a measured claim of eligibility. Resource evidence uses cgroup total usage including Ray siblings where limited, otherwise conservative whole-host total-minus-available accounting.

Example future target command from repository root (supply real billing values; not executed):

```sh
python -m experiments.qwen3_bonus.perm_launch \
  --base experiments/qwen3_bonus/artifacts/models/base \
  --data experiments/qwen3_bonus/artifacts/perm-grpo-20261024/data \
  --preflight experiments/qwen3_bonus/artifacts/perm-grpo-20261024/preflight/report.json \
  --reward-candidate experiments/qwen3_bonus/artifacts/perm-grpo-20261024/models/reward-1.7b \
  --reward-candidate experiments/qwen3_bonus/artifacts/models/reward \
  --run experiments/qwen3_bonus/artifacts/perm-grpo-20261024/run \
  --hourly-rate "$ACTUAL_HOURLY_YUAN" \
  --billing-quantum-seconds "$ACTUAL_QUANTUM_SECONDS" \
  --rental-started-at "$ACTUAL_RENTAL_START_ISO8601" \
  --preparation-cost-yuan "$ACTUAL_PREPARATION_YUAN" \
  --shutdown-script-sha256 "$VERIFIED_PLATFORM_SHUTDOWN_SHA256" --wait
```

`--selection PATH` remains the strict preselected mode. It authenticates the saved resource evidence and recalculates scoring eligibility against cap minus actual rounded rental cost. Save reserve is subtracted once; CPU preparation is already excluded from the GPU cap. Automatic preparation computes the same live remaining allowance after calibration.

## Remaining findings

- Calibration integrity accepts genuine failed final-gate reports for audited fallback; training loading still requires a passed gate. A regression reverses actual fixture preference raw scores, recomputes genuine final metrics and verifies failure is retained rather than rejected.
- Dev candidates now derive from all 32 unique frozen dev cases and validated four-axis reviews, with replayable bundle/sheet/key/review evidence and actual checkpoint hash. Three old arbitrary-summary fixtures now build complete authenticated candidates. Partial/unbound summary rejection remains covered.
- Remote collection accepts actual `run/adapter_snapshots/step-*/adapter_model.safetensors` and accompanying metadata while excluding full checkpoints.
- Portable base identity binds repo/revision and loader-sensitive inventory file hashes, excluding documentation/host serialization. Local preflight explicitly verifies original raw nonweight metadata and records inventory-based identity even when raw weights are absent; target launch independently requires all raw weights and metadata to match that identity. This does not attest that missing local raw weights were read. Existing receipts must be regenerated through actual inference; no old receipt was relabeled.
- Eight-longest calibration benchmark is based on actual tokenizer full-history plus response length, records prompt/template and response token counts, and excludes invalid/skipped calls. Reports contain platform, versions and thread settings. Local timing is exploratory and is never reused as target timing by automatic preparation.

## Verification

From `/path/to/solaceai`:

```sh
experiments/qwen3_bonus/.venv-tools/bin/python -m pytest experiments/qwen3_bonus/tests/test_perm*.py experiments/qwen3_bonus/tests/test_gdpo*.py -q
```

Result: **100 passed, 1 skipped in 2.88 seconds**. The skip is the legacy FastAPI route test because FastAPI is absent from the tools environment; a second covering run adds the existing root environment packages. Final default-path and exact download-sidecar exclusions are included. Sidecar regressions still reject injected chat templates, weight indexes and additional weights. Coverage includes fake-boundary launch creating a preparation manifest without passed selection, single initialize/select/fit order, budget arithmetic, canonical content verification, actual snapshot layout and arbitrary-dev-summary rejection. Fixtures establish control flow/integrity, not target CUDA memory, GPU checkpoint round-trip, reward quality, or charged fees.

Parent owns fresh local calibration/preflight regeneration, server synchronization and readiness documentation. Source changes make old calibration code bindings stale. No production configuration was changed.

Final covering verification, including the existing root FastAPI dependency, completed with **101 passed, no skips, in 3.20 seconds**:

```sh
experiments/qwen3_bonus/.venv-tools/bin/python -c "import site;site.addsitedir('.venv/lib/python3.11/site-packages');import pytest;from pathlib import Path;raise SystemExit(pytest.main([str(p) for pattern in ('test_perm*.py','test_gdpo*.py') for p in sorted(Path('experiments/qwen3_bonus/tests').glob(pattern))]+['-q']))"
```

## Final acceptance residual: canonical dev split

`build_dev_candidate(..., dev_manifest_path=None)` now defaults to the experiment's canonical `data/dataset_manifest.json`. It requires `frozen=true`, verifies the actual sibling `response_dev.jsonl` SHA256, requires exactly 32 unique canonical IDs and compares every case field with the reviewed bundle (only row ordering may differ). The candidate carries manifest path/SHA256 and dev-file SHA256; replayable evidence includes the explicit manifest path so selection and frozen-selection verification recheck both files and exact contents. This change touches only `perm_evaluation.py` and evaluation tests, outside reward calibration dependencies.

Synthetic tests write explicit local 32-case data/manifest fixtures. New cases reject test-ID substitution and custom prompts even with valid blinded reviews, reject manifest and split drift after candidate construction, and accept ID-order normalization. Evaluation-only verification: **11 passed in 1.33 seconds**.

Final covering suite rerun after canonical dev binding (same root dependency command above): **107 passed, no skips, in 3.97 seconds**.
