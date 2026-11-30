"""Pack the two retained v3 response residuals into a single PEFT adapter."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.solace_v3.classifier_assets import (
    EMOTION_TARGETS, SIZES, adapter_config, adapter_shapes, seal_adapter, sha256, verify_adapter, write_json,
)

SOURCE_HASHES = {
    'stage1_sft/sft_adapter': '7910c3b0034489ff74f53d18d31c84d7080c162b5335811425296b9fe8fc1ece',
    'stage2_gspo/best_adapter': 'e1fbd6dbbf45d3bea0d8b18ccf409f23515721e3d0864bd4402c05948b4a4812',
}


def pack_response(source: Path, destination: Path) -> dict:
    import numpy as np
    from safetensors.numpy import load_file, save_file

    source_adapters = []
    shapes = adapter_shapes(32, SIZES)
    for subdir, checksum in SOURCE_HASHES.items():
        weights = source / subdir / 'adapter_model.safetensors'
        config = json.loads((weights.parent / 'adapter_config.json').read_text())
        if (sha256(weights) != checksum or config['r'] != 32 or config['lora_alpha'] != 64
                or config['bias'] != 'none' or config.get('use_rslora') or config.get('use_dora')
                or config.get('rank_pattern') or config.get('alpha_pattern')
                or set(config['target_modules']) != SIZES.keys()):
            raise ValueError(f'Source adapter does not match the pinned response stack: {subdir}')
        tensors = load_file(weights)
        if set(tensors) != shapes.keys() or any(tensors[key].shape != shape or
                tensors[key].dtype != np.float32 or not np.isfinite(tensors[key]).all()
                for key, shape in shapes.items()):
            raise ValueError(f'Invalid source tensor inventory: {subdir}')
        source_adapters.append(tensors)

    packed = {
        key: np.concatenate([adapter[key] for adapter in source_adapters],
                            axis=0 if key.endswith('.lora_A.weight') else 1)
        for key in shapes
    }
    rng = np.random.default_rng(3407)
    max_error = 0.0
    for a_key, (_, in_features) in shapes.items():
        if not a_key.endswith('.lora_A.weight'):
            continue
        b_key = a_key.replace('.lora_A.', '.lora_B.')
        probe = rng.normal(size=(3, in_features)).astype(np.float32)
        original = 2 * sum((probe @ adapter[a_key].T) @ adapter[b_key].T for adapter in source_adapters)
        combined = 2 * ((probe @ packed[a_key].T) @ packed[b_key].T)
        np.testing.assert_allclose(combined, original, rtol=1e-5, atol=1e-7)
        max_error = max(max_error, float(np.max(np.abs(combined - original))))

    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    report = {'kind': 'rank_concatenation', 'input_sha256': SOURCE_HASHES,
              'checked_projections': len(shapes) // 2, 'max_fp32_residual_abs_error': max_error}
    with TemporaryDirectory(dir=destination.parent) as temporary:
        stage = Path(temporary) / 'adapter'
        stage.mkdir()
        save_file(packed, stage / 'adapter_model.safetensors', metadata={'format': 'pt'})
        seal_adapter(stage, 'response', report, trained=True)
        verify_adapter(stage, 'response')
        stage.rename(destination)
    return report


def zero_fixture(destination: Path) -> None:
    import numpy as np
    from safetensors.numpy import save_file

    destination.mkdir()
    tensors = {name: np.zeros(shape, dtype=np.float32)
               for name, shape in adapter_shapes(8, EMOTION_TARGETS).items()}
    save_file(tensors, destination / 'adapter_model.safetensors', metadata={'format': 'pt'})
    seal_adapter(destination, 'emotion', {'kind': 'zero_compatibility_fixture'}, trained=False)
    verify_adapter(destination, 'emotion', fixture=True)


def restore_sources(packed: Path, destination: Path) -> dict[str, str]:
    """Recover the two original FP32 residual files for the reference evaluator."""
    import numpy as np
    from safetensors import safe_open
    from safetensors.numpy import save_file

    verify_adapter(packed, 'response')
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    config = {**adapter_config('response'), 'r': 32, 'lora_alpha': 64}
    with TemporaryDirectory(dir=destination.parent) as temp:
        staging = Path(temp) / 'sources'
        with safe_open(packed / 'adapter_model.safetensors', framework='np') as source:
            for index, (subdir, expected) in enumerate(SOURCE_HASHES.items()):
                path = staging / subdir
                path.mkdir(parents=True)
                weights = path / 'adapter_model.safetensors'
                select = slice(32 * index, 32 * (index + 1))
                tensors = {}
                for key in source.keys():
                    tensor = source.get_tensor(key)
                    tensors[key] = np.ascontiguousarray(
                        tensor[select, :] if key.endswith('.lora_A.weight') else tensor[:, select])
                save_file(tensors, weights, metadata={'format': 'pt'})
                if sha256(weights) != expected:
                    raise ValueError(f'Restored weight fingerprint mismatch: {subdir}')
                write_json(path / 'adapter_config.json', config)
        staging.rename(destination)
    return SOURCE_HASHES.copy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--zero-fixture', type=Path)
    parser.add_argument('--restore', action='store_true', help='Restore original response residuals from the packed adapter')
    args = parser.parse_args()
    if args.restore:
        if args.zero_fixture:
            parser.error('--zero-fixture applies to packing only')
        print(json.dumps(restore_sources(args.source, args.output)))
        return
    print(json.dumps(pack_response(args.source, args.output)))
    if args.zero_fixture:
        zero_fixture(args.zero_fixture)


if __name__ == '__main__':
    main()
