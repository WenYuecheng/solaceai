# Final acceptance re-review

Verdict: **five of the six final-review findings are resolved; finding 4 is partially resolved and retains one P2 evidence-binding gap.** No concrete blocker in the default automatic GPU launch control flow was identified by this source review. This does not establish target memory eligibility or a successful GPU update.

Scope: read final-review.md, task-final-fixes-report.md, final launch/entry preparation path, calibration integrity/selection, dev candidate construction/replay, remote collection, base content identity and associated focused regression source. No broad tests repeated; parent reports 203 full experiment tests plus two real silent-watchdog/atomic-file tests passed. No GPU, SSH, download, paid operation, shutdown or source edit performed. Only this review file was written.

## Six findings

1. **Resolved.** Omitting `--selection` now creates a provisional preparation manifest and starts the existing independent watchdog. The worker samples baseline memory, initializes actor/reference/rollout once, prepares reward evidence, freezes selection and then calls fit using the same workers. Sequential isolated target CPU children provide calibration measurements. The setup/budget stop path remains active throughout preparation. Reward manager loading is deferred until a passed selection exists.

2. **Resolved.** `make_candidate` uses `load_calibration(..., require_passed=False)` and still recomputes report integrity/gate. Failed measured candidates remain audited and cannot become eligible; training uses the default passed-only loader. Automatic preparation requires both pinned local inventories, records headroom rejections, and prefers eligible 1.7B over 0.6B.

3. **Resolved.** `live_resources` computes remaining allowance from cap minus actual rounded rental cost, uses the actual rate, and subtracts the save reserve once through selection policy. Strict preselected launch recomputes eligibility against live remaining allowance; automatic preparation does likewise after target calibration.

4. **Partially resolved — [P2] Bind the reviewed 32 cases to the canonical frozen dev dataset.** `experiments/qwen3_bonus/perm_evaluation.py:95-119` now derives metrics from complete replayable 32-case reviews and checkpoint-bound captures, rejecting arbitrary summary counts. However, neither this function nor `_validate_bundle` compares case IDs/content to `data/response_dev.jsonl` or the frozen dataset manifest. `gdpo_evaluation.freeze_captures:76-119` only validates/schema-checks and hashes caller-supplied rows. Consequently 32 custom/altered cases, or 32 test cases relabeled `split=dev`, can still determine checkpoint selection while passing this evidence chain. This leaves the original finding's matching-dev-IDs/manifest requirement unresolved. Verify the exact canonical dev rows/IDs against a verified manifest at bundle/candidate construction, retain that dataset binding in the selection evidence, and reject a same-count substituted split. Source trace suffices to establish this gap; no broad test rerun was needed.

5. **Resolved.** Collection recognizes `run/adapter_snapshots/step-*/adapter_model.safetensors` and allowed adapter metadata while excluding checkpoint/optimizer trees. Regression source uses the trainer's actual run-relative layout.

6. **Resolved.** Portable base identity hashes approved repo/revision plus inventoried loader-input content digests, excluding host serialization/documentation and exact `*.safetensors.ranges.json` sidecars. Target launch independently verifies raw base weights before comparing identity; standalone injected chat templates remain rejected. Local inventory-only compatibility mode explicitly does not attest raw weight reads. The actual local inference receipt must be regenerated with the new content identity; deployment and fresh native CPU verification remain parent-owned.

## Readiness boundary

The automatic path closes the former selection/initialized-worker circular dependency without a second optimizer initialization or manual evidence fabrication. Source review found no remaining default-launch control-flow blocker. Paid-run readiness still depends on completed deployment/native verification and the supervised target preparation producing an eligible measured candidate within budget. The residual dev binding gap affects checkpoint evaluation/selection acceptance and should be fixed before that phase is declared ready.

## Final residual re-review

**Final verdict: all six reviewed findings are resolved in the current source.** This supersedes the partial-resolution verdict above.

Reviewed only the latest canonical-dev binding change and its regression source. `build_dev_candidate` defaults to the approved frozen manifest, requires the dev file hash to match that manifest, validates 32 unique canonical IDs, and compares complete per-ID case content with the reviewed bundle. It records manifest path/hash and dev data hash in replayable evidence. `select_checkpoint` rebuilds candidates from that evidence and requires exact equality, catching later manifest/data drift. The explicit alternate manifest argument is a caller-selected source boundary; production's default remains the approved manifest. Added regressions cover substituted IDs, changed prompts, manifest/data drift, and harmless row ordering. No tests repeated; parent reports 107 covering tests passed without skips.

No unresolved finding or concrete default GPU launch control-flow blocker remains in this review scope. Deployment/native CPU verification and actual supervised target preparation remain operational evidence to be completed by the parent; this acceptance does not claim measured GPU eligibility, successful training, or model quality.
