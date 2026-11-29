"""Local packaging, Drive upload manifest, and post-Colab adapter export for serving.py."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tarfile

from experiments.qwen3_bonus.common import ROOT, output_path, sha256, write_json
from experiments.qwen3_bonus.models import SOURCES

BASE_MODEL = SOURCES['base']['repo_id']
BASE_REVISION = SOURCES['base']['revision']
ALLOWED_TARGET_MODULES = {
    'q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj',
}


def build_colab_bundle(data_dir: Path, bundle_path: Path) -> dict:
    """Package colab_v2 code + required shared modules + v2 dataset into one verified tar.gz."""
    data_dir = Path(data_dir).resolve()
    bundle_path = output_path(bundle_path)
    bundle_path.parent.mkdir(parents=True, exist_ok=True)

    manifest_path = data_dir / 'dataset_manifest_v2.json'
    if not manifest_path.is_file():
        raise FileNotFoundError(f'Missing v2 dataset manifest: {manifest_path}')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    for fname, entry in manifest['files'].items():
        fpath = data_dir / fname
        if sha256(fpath) != entry['sha256']:
            raise ValueError(f'Dataset file hash mismatch before bundling: {fname}')

    code_files = [
        ROOT / '__init__.py',
        ROOT / 'common.py',
        ROOT / 'models.py',
        ROOT / 'perm_models.py',
        ROOT / 'rewards.py',
        ROOT / 'gdpo_rewards.py',
        ROOT / 'colab_v2' / '__init__.py',
        ROOT / 'colab_v2' / 'rewards_v2.py',
        ROOT / 'colab_v2' / 'train_colab.py',
    ]
    for cf in code_files:
        if not cf.is_file():
            raise FileNotFoundError(f'Missing required bundle file: {cf}')

    project_root = ROOT.parents[1]
    archived = []
    with tarfile.open(bundle_path, 'w:gz') as tar:
        # Ensure experiments/__init__.py exists in archive for clean module imports on Colab
        exp_init = project_root / 'experiments' / '__init__.py'
        if exp_init.is_file():
            tar.add(exp_init, arcname='experiments/__init__.py')
            archived.append('experiments/__init__.py')
        for cf in code_files:
            rel = str(cf.relative_to(project_root))
            tar.add(cf, arcname=rel)
            archived.append(rel)
        for fname in (*manifest['files'].keys(), 'dataset_manifest_v2.json'):
            fpath = data_dir / fname
            arc = f'colab_data/{fname}'
            tar.add(fpath, arcname=arc)
            archived.append(arc)
        teacher_file = data_dir / 'sft_teacher_distilled.jsonl'
        if teacher_file.is_file():
            tar.add(teacher_file, arcname='colab_data/sft_teacher_distilled.jsonl')
            archived.append('colab_data/sft_teacher_distilled.jsonl')

    summary = {
        'bundle_path': str(bundle_path),
        'bundle_bytes': bundle_path.stat().st_size,
        'bundle_sha256': sha256(bundle_path),
        'dataset_manifest_sha256': sha256(manifest_path),
        'archived_files': archived,
    }
    write_json(bundle_path.with_suffix('.manifest.json'), summary)
    return summary


def export_colab_adapter(run_dir: Path, output_adapter_dir: Path, *, adapter_subdir: str | None = None) -> dict:
    """Validate a downloaded Colab PEFT response LoRA and export with serving.py provenance."""
    run_dir = Path(run_dir).resolve()
    result_path = run_dir / 'training_result.json'
    if not result_path.is_file():
        raise FileNotFoundError(f'Missing training_result.json in {run_dir}')
    result = json.loads(result_path.read_text(encoding='utf-8'))
    if result.get('trained') is not True or int(result.get('steps', 0)) <= 0:
        raise ValueError('Run has no completed training steps')
    if result.get('stop_reason') == 'nonfinite_metrics':
        raise ValueError('Refusing to export non-finite training run')
    if result.get('base_revision') != BASE_REVISION:
        raise ValueError(f"Base revision mismatch: {result.get('base_revision')} != {BASE_REVISION}")

    src_adapter = (run_dir / adapter_subdir) if adapter_subdir else (run_dir / 'final_adapter')
    cfg_path = src_adapter / 'adapter_config.json'
    weights_path = src_adapter / 'adapter_model.safetensors'
    if not cfg_path.is_file() or not weights_path.is_file():
        raise FileNotFoundError(f'Incomplete PEFT adapter in {src_adapter}')

    cfg = json.loads(cfg_path.read_text(encoding='utf-8'))
    r = cfg.get('r')
    targets = set(cfg.get('target_modules') or [])
    if (
        cfg.get('peft_type') != 'LORA'
        or cfg.get('task_type') != 'CAUSAL_LM'
        or type(r) is not int
        or not 1 <= r <= 8
        or not targets
        or not targets.issubset(ALLOWED_TARGET_MODULES)
        or cfg.get('modules_to_save')
        or cfg.get('bias', 'none') != 'none'
    ):
        raise ValueError(f'Adapter layout incompatible with local MLX serving.py: r={r}, targets={sorted(targets)}')

    out = output_path(output_adapter_dir)
    if out.exists():
        raise FileExistsError(f'Adapter output already exists (immutable): {out}')
    out.mkdir(parents=True)

    shutil.copyfile(weights_path, out / 'adapter_model.safetensors')
    normalized_cfg = {
        **cfg,
        'base_model_name_or_path': BASE_MODEL,
        'revision': BASE_REVISION,
        'target_modules': sorted(targets),
    }
    write_json(out / 'adapter_config.json', normalized_cfg)

    manifest = {
        'base_model': BASE_MODEL,
        'base_revision': BASE_REVISION,
        'task': 'response',
        'rank': r,
        'alpha': cfg.get('lora_alpha'),
        'target_modules': sorted(targets),
        'adapter_weights_sha256': sha256(out / 'adapter_model.safetensors'),
        'adapter_config_sha256': sha256(out / 'adapter_config.json'),
        'training_result_sha256': sha256(result_path),
        'trained': True,
        'actual_algorithm': result.get('actual_algorithm', 'perm_grpo_v2'),
        'completed_step': int(result['steps']),
    }
    write_json(out / 'bonus_adapter.json', manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)

    b = sub.add_parser('bundle')
    b.add_argument('--data-dir', type=Path, default=ROOT / 'artifacts/colab-v2-20261126/data')
    b.add_argument('--output', type=Path, default=ROOT / 'artifacts/colab-v2-20261126/solaceai_colab_v2_bundle.tar.gz')

    e = sub.add_parser('export')
    e.add_argument('--run-dir', type=Path, required=True)
    e.add_argument('--output', type=Path, default=ROOT / 'artifacts/adapters/solace-response-perm-v2')
    e.add_argument('--adapter-subdir', type=str, default=None)

    args = parser.parse_args()
    if args.action == 'bundle':
        print(json.dumps(build_colab_bundle(args.data_dir, args.output), ensure_ascii=False, indent=2))
    else:
        print(json.dumps(export_colab_adapter(args.run_dir, args.output, adapter_subdir=args.adapter_subdir), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
