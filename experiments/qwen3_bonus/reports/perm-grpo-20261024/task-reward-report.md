# PERM reward, data and calibration implementation

Implemented only new perm_rewards.py, perm_data.py, perm_models.py, perm_calibration.py and three test_perm files. Existing GDPO/production code and artifacts remain unchanged. The initial category-axis metadata draft was preserved as data-draft-category-metadata; corrected immutable data is in data/.

## Interfaces

- perm_rewards.component_scores(raw_rm, text, constraints, calibration) returns fixed keys: score, raw_rm, raw_rm_applicable, main, preference, constraint, constraint_applicable, invalid, invalid_reason, repeat_ratio, length_checks, score_before_gate, group_gate. Invalid outputs have score=-1, preference=0 and skipped RM raw_rm=None. Length checks are booleans for logging only. Applicable constraints exclude max_chars; unsupported rules fail. Harmonic scalar and repetition penalty follow the brief.
- apply_group_gate(score_records, uids) returns (new_records, metrics). Exactly two responses per UID, including shuffled order, are required. Metrics are groups/gated_groups/gated_responses. Only both-valid, applicable, C=0 groups are set to zero; invalid=-1 is retained.
- FrozenPermRewardModel verifies local inventory, uses inherited CPU FP32 loader, excludes system messages, validates alternating original user/assistant history, uses RM's own template and add_special_tokens=False. No truncation; context overflow fails. Single-entry process cache. Legacy model behavior unchanged.
- load_calibration(path) requires PERM reward/input specifications, finite median/IQR, passed final 20-pair>=16 and frozen-eight>=7 gate, manifest hash and code hash bindings. compute_score additionally checks model inventory identity. Absolute data_manifest_path is intentionally host-bound: score/calibrate on training host, or create a new calibration there.
- perm_models.CANDIDATES pins approved 1.7b and 0.6b identities; verify_model checks every recorded SHA256 and required inventory members. Explicit download support is available but was not run.

## Data and artifact schema

`python -m experiments.qwen3_bonus.perm_data --old-dir experiments/qwen3_bonus/artifacts/gdpo-20261024/data --reviewed-sheet experiments/qwen3_bonus/artifacts/gdpo-20261024/calibration_reviewed.json --output experiments/qwen3_bonus/artifacts/perm-grpo-20261024/data`

Executed successfully with .venv-eval Python. Original train256/dev32/test80 JSONL bytes, IDs, prompts, dialogue IDs and split membership exactly preserved. Original manifest and all recorded inherited files were SHA256-verified. New manifest records inherited_manifest_sha256, inherited_files, reviewed_sheet_sha256, equality audit, file inventory, schemas, reward_spec, task_delivery_ids and train_no_applicable_checks=192. Explicit Arrow schema includes original constraints/messages plus checks, length_checks, reward_spec, semantic_requirements and check_interpretation. Four semantic axes: emotional_understanding, empathic_expression, needs_satisfaction, overall_quality. Requirements belong to needs_satisfaction; other axes contain universal evidence guidance. Declarative checks do not measure semantic completion.

Exactly eight frozen IDs selected model-blind from original context/delivery pairs with semantic requirements: gdpo-cal-00,01,02,04,05,08,14,15. Reviewed sheet must preserve original labels/responses/prompts/rules/requirements and all twenty identities. Annotation is inherited user-authorized model review, not human gold. These cases cover requested structural delivery and latest-context conflicts; they cannot certify broad semantic generalization.

## Calibration and selection CLI

`python -m experiments.qwen3_bonus.perm_calibration score --data DATA_DIR --model LOCAL_MODEL --output CALIBRATION_JSON --execute`

No model inference, download, GPU operation, paid call or SSH was executed in this subtask. Actual scoring requires --execute. Manifest inputs are verified first. Normalization computes median and linear-interpolated IQR from actual valid raw samples only. Invalid samples skip RM. Report stores raw ordering separately from before/after harmonic gate records, four method comparisons, ties/causes, 20/8 final gate, longest-eight re-scoring timings, actual Torch thread count, process peak RSS, complete model identity, code/data/input/labels fingerprints. Only harmonic receives group gating; original sigmoid(raw)-.2D, calibrated P-.1D, and arithmetic stay unchanged for mechanism isolation. Peak RSS is process-wide high water; use a fresh process per candidate. RM-only benchmark explicitly does not establish whole-system eligibility.

`python -m experiments.qwen3_bonus.perm_calibration select --candidates CANDIDATES_JSON --resources RESOURCES_JSON --output SELECTION_JSON`

Pure select_model(candidates,resources) validates pinned identities, explicit finite billing/resource numbers and eligibility, preferring 1.7b otherwise 0.6b; no eligible candidate => selected=null, passed=false. Each candidate requires repo_id/revision/model_path/model_inventory_sha256/calibration_path/calibration_sha256/gate_passed/peak_rm_bytes/seconds_per_response. Resources require physical_memory_bytes, cgroup_limit_bytes (nullable), runtime_bytes, actor_ref_offload_bytes, offload_verified, remaining_training_yuan, hourly_yuan, prep_setup_save_reserve_yuan. Effective limit is min(physical,cgroup). Total RM/runtime/offload estimate must fit 80%; 512-response predicted scoring cost must fit 25% of remaining budget after reserves. Missing offload confirmation fails closed.

Selection output: schema_version, passed, selected={repo_id,revision,model_path,model_inventory_sha256,calibration_path,calibration_sha256}, candidate_audits, resource_sha256, candidate_evidence_sha256, input_format/input_format_sha256, selection_sha256. Caller supplies measured, verified evidence; pure selection does not inspect running remote processes or independently authenticate candidate report claims. Parent launch must verify calibration_path/calibration_sha256, inventory hash, resource snapshot and selection checksum before launch.

## Verification

TDD: missing-module failures observed before implementation; later nonfinite-calibration and semantic-axis regression failures observed before corrections. Focused reward/gate, schema/equality, normalization/gate and cgroup/budget/fallback tests pass: 9 passed. Both Python environments were needed: .venv has pytest, .venv-eval has pyarrow. Combined command:

`.venv-eval/bin/python -c "import sys;sys.path.append('/path/to/solaceai/.venv/lib/python3.11/site-packages');import pytest;raise SystemExit(pytest.main(['experiments/qwen3_bonus/tests/test_perm_rewards.py','experiments/qwen3_bonus/tests/test_perm_data.py','experiments/qwen3_bonus/tests/test_perm_calibration.py','-q']))"`

Compilation also passed. No actual calibration scores or eligibility result fabricated. Remaining operational work: actual fresh-process CPU candidate calibration, resource/offload evidence, selection and parent launch validation.

## Review fixes (supersede initial selection trust notes)

All four findings in task-reward-review.md addressed. `select_model` now authenticates candidate fields against `make_candidate(calibration_path)` instead of accepting caller measurements. The boundary rehashes actual calibration, verifies exact code dependency set, input fingerprint, data manifest plus every frozen input and labels, recomputes median/IQR from raw records, regenerates harmonic pre/final scores from the actual frozen responses, and recomputes 20/8 final gates. Model identity and all source inventory files are verified; reported timing/RSS are derived from benchmark evidence. Candidate claim mismatches reject. New CLI: `python -m experiments.qwen3_bonus.perm_calibration make-candidate --calibration CALIBRATION_JSON --output CANDIDATE_JSON`.

The exact fingerprint set now includes perm_calibration.py, perm_rewards.py, perm_models.py, perm_data.py, rewards.py, gdpo_rewards.py, gdpo_data.py, data.py, common.py and models.py. Omitting any dependency rejects. Existing code hash drift invalidates calibration.

Selection additionally requires resources.evidence_path and evidence_sha256 pointing to an actual JSON snapshot. All resource fields must match snapshot values; phase must be actor_reference_initialized/full_step, offload_verified=true, and memory_metric_definitions must be present. Numeric resource fields including cgroup limits reject NaN/Infinity/bools/strings; explicit null cgroup means unavailable. Output inlines candidates and resources as well as their hashes for launch-side re-evaluation. Parent independently verifies current hardware/pricing/budget before reusing evidence. `estimate_untrusted` retains isolated policy arithmetic for synthetic unit tests, but ALWAYS returns passed=false, selected=null and evidence_verified=false; estimated_passed/estimated_selected are non-authorizing diagnostics only.

Inventory verification rejects unlisted loader-sensitive templates/config/index/weight files and executable or alternate pickle weights. Safetensors headers/shapes/dtypes/extents must match actual complete file bodies; sharded index weight_map must exactly match actual tensors/shards; ambiguous weight alternatives reject.

Regression evidence: observed failures for injected unlisted template, cgroup NaN/Inf/bool/string and missing make_candidate boundary before implementation. Added tests for complete bound fixture report+inventory, altered measurements/final score rejection, missing inherited rewards.py hash, truncated safetensors with refreshed inventory hash, and boolean runtime input. The synthetic report fixture is used only within tests; no actual inference/selection artifact was fabricated. Latest covering suite is 19 tests (17 reward/calibration plus 2 data/schema); compileall succeeds. Final data freeze unchanged.
