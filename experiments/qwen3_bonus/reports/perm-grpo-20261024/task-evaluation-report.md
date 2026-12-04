# PERM four-dimensional evaluation implementation report

Implemented offline evaluation only. No generation, network request, paid API call, real training run, experimental preference score, or human validation claim was made. All verification data were explicit synthetic fixtures in temporary directories.

## Files and reuse

- `experiments/qwen3_bonus/perm_evaluation.py`: PERM protocol, four-dimensional rubric, frozen capture validation, blinded sheets, dev selection, report, native training figures, and dev quality/time curve.
- `experiments/qwen3_bonus/tests/test_perm_evaluation.py`: fixture-based integrity, scoring, selection, plotting, and complete CLI pipeline tests.
- Parent-approved backward-compatible keyword parameterization of `gdpo_evaluation.py`: variants for capture validation, variants/target/contrasts for sheets and statistics, and optional plot panels. Original defaults and tests remain compatible. No global monkeypatch occurs in production code.

## Public Python API

`freeze_captures(rows, captures, *, split)` validates existing frozen rows and responses. Variants are exactly base, grpo32, current, perm_grpo. Test split requires 80 unique cases. Capture records require the original pinned base revision, one identical converted-base SHA256, constant adapter SHA256 per variant, temperature 0, max_tokens 256, one constant valid chat_template_sha256, and quantization `4bit`. Prompts must match frozen cases. Base must have no adapter. PERM bundle includes actual_algorithm=perm_grpo and protocol digest.

`make_pair_sheets(bundle, seed=3407, recheck_fraction=.2)` verifies the entire bundle and creates randomized anonymous response pairs against current/base/grpo32. Prompts, requirements, constraints and rubric are retained. Public rows contain no case identity or side assignment. Twenty percent swapped rechecks are included per contrast. CLI writes exclusive public sheets and a separately created private key with mode 0600 from its first byte; existing destinations cannot be overwritten. `protocol_document()` returns the reusable review protocol/rubric.

`validate_reviews(sheet, reviews)` binds the exact sheet digest, explicit model reviewer identity and provenance, one annotation per original/recheck, preference/rationale, semantic_completed boolean, severe categories with reasons, and four finite scores in [1,5]: emotional_understanding, empathic_expression, needs_satisfaction, overall_quality. Bool, null, NaN and out-of-range scores fail.

`select_checkpoint(candidates)` computes arithmetic mean of the four required dimensions and delegates the lexicographic rule: severe count minimum, semantic completion maximum, mean maximum, earlier step. Test-split candidates are rejected. `freeze_selection(candidates, destination)` verifies actual adapter digest and exclusively freezes selected candidate, protocol, rule, input and code hashes. `verify_selection(path)` rehashes the adapter. `verify_test_selection(bundle, path)` additionally checks every perm_grpo test capture against the frozen dev-selected adapter. The report CLI invokes this verification before evaluating review data; there is no selection from test.

`evaluate_reviews(bundle, sheet, key, reviews)` verifies deterministic sheet/key against frozen captures and returns per-item original scoring, complete raw reviews including rechecks, four-dimensional variant means, arithmetic mean, semantic completion, severe-case count, wins/ties/losses and preference rate. Main contrast is perm_grpo vs current; base and grpo32 contrasts remain separate. Each test contrast denominator is exactly 80 original cases; rechecks only contribute consistency statistics. PERM responses occurring in three contrasts are averaged within case before summary. Paired dialogue-cluster bootstrap preserves all paired turns when resampling and records seed3407/draw count. Output hashes bind inputs and implementation, and states model review is not human/clinical validation.

`plot_training_logs(logs, output, *, rollouts=None)` reuses the figure renderer with native recorded PERM metrics: preference, applicable constraint mean, main/repeat means, invalid/gate/applicable ratios, native advantage nonzero/std, KL, group differences/std/zero ratios and CPU reward/actor update/checkpoint/step durations. Time axis uses only cumulative recorded seconds (`elapsed_seconds` or `cumulative_train_seconds`). Unavailable metrics are listed as missing, and empty panels explicitly say no values were synthesized.

`plot_dev_curve(snapshots, logs, output)` accepts dev-only four-axis summaries, joins exact checkpoint step to recorded cumulative time, saves observed points and input hashes, and labels absent snapshots/timestamps as missing. It never interpolates or generates missing metrics.

## CLI

Run from repository root:

```text
python -m experiments.qwen3_bonus.perm_evaluation --help
python -m experiments.qwen3_bonus.perm_evaluation freeze --data CASES.jsonl --data-sha256 SHA --captures CAPTURES.json --captures-sha256 SHA --split dev|test --output BUNDLE.json
python -m experiments.qwen3_bonus.perm_evaluation sheets --bundle BUNDLE.json --bundle-sha256 SHA --output NEW_SHEET_DIRECTORY
python -m experiments.qwen3_bonus.perm_evaluation select --candidates DEV_CANDIDATES.json --candidates-sha256 SHA --output SELECTION.json
python -m experiments.qwen3_bonus.perm_evaluation report --bundle BUNDLE.json --bundle-sha256 SHA --sheet SHEET.json --sheet-sha256 SHA --key PRIVATE_KEY.json --key-sha256 SHA --reviews REVIEWS.json --reviews-sha256 SHA --selection SELECTION.json --selection-sha256 SHA --output REPORT.json
python -m experiments.qwen3_bonus.perm_evaluation plot --logs steps.jsonl --logs-sha256 SHA --logs-jsonl --rollouts rollouts.jsonl --rollouts-sha256 SHA --output NEW_FIGURE_DIRECTORY
python -m experiments.qwen3_bonus.perm_evaluation dev-curve --snapshots DEV_SUMMARIES.json --snapshots-sha256 SHA --logs steps.jsonl --logs-sha256 SHA --logs-jsonl --output NEW_CURVE_DIRECTORY
```

All JSON inputs require independently recorded exact file SHA256. Cases and optional rollout files are JSONL; captures/candidates/reviews/snapshots are JSON. Output paths use the existing experiment-root confinement and exclusive artifact writer.

## Test evidence

TDD red phase: first four new tests failed because the PERM module did not exist. Subsequent capture-format/plot requirements failed before adding the missing checks/plot APIs. Green phases passed after implementation.

Final command:

```text
python -m pytest experiments/qwen3_bonus/tests/test_evaluation.py experiments/qwen3_bonus/tests/test_gdpo_evaluation.py experiments/qwen3_bonus/tests/test_perm_evaluation.py -q
29 passed in 0.92s
```

Also verified `python -m experiments.qwen3_bonus.perm_evaluation --help` lists freeze/sheets/select/report/plot/dev-curve. The complete freeze→sheets→select→report CLI path was exercised with 80 synthetic cases; no real test material was scored. Existing GDPO tests pass unchanged.

## Limits

The implementation consumes externally captured responses, reviewer annotations, actual logs and actual checkpoint files. Those inputs do not yet constitute real PERM results. Missing training/dev metrics remain missing. Captured quantization/template metadata are strict declarations bound into hashes; this offline tool does not execute inference to independently inspect the runtime.
