"""Pinned shared Qwen3 assets and PEFT export validation."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

BASE_MODEL = 'Qwen/Qwen3-1.7B'
BASE_REVISION = '70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'
LABELS = ('正常', '焦虑', '低落', '高风险')
SEED = 3407
SIZES = {
    'q_proj': (2048, 2048), 'k_proj': (2048, 1024), 'v_proj': (2048, 1024),
    'o_proj': (2048, 2048), 'gate_proj': (2048, 6144),
    'up_proj': (2048, 6144), 'down_proj': (6144, 2048),
}
EMOTION_TARGETS = ('q_proj', 'v_proj')
BASE_FILES = {
    'config.json': '1ddb5b89ebc90dcb417a45c213d818577e65976454d29385c8f6140771d95197',
    'generation_config.json': '2325da0f15bb848e018c5ae071b7943332e9f871d6b60e2ed22ca97d4cb993d2',
    'merges.txt': '8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5',
    'model-00001-of-00002.safetensors': '169ad53ec313c3a34b06c0809216e4fc072cce444a5d4ff2b59690d064130ed5',
    'model-00002-of-00002.safetensors': '912becff8d60672aa8628ef08c05898d9adf17c2ad4ae3caf99b065622fdeff9',
    'model.safetensors.index.json': '0d660e94b165eb912669a5249dff44b83188c4777a07ddb9611fb78d91b0578d',
    'tokenizer.json': 'aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4',
    'tokenizer_config.json': 'd5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101',
    'vocab.json': 'ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910',
}


def sha256(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path: Path, data) -> None:
    with NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(row) for row in path.read_text(encoding='utf-8').splitlines() if row.strip()]


def verify_base(path: Path) -> None:
    for name, digest in BASE_FILES.items():
        if sha256(path / name) != digest:
            raise ValueError(f'Pinned base hash mismatch: {name}')
    extra = {'chat_template.jinja', 'adapter_config.json', 'model.safetensors',
             'config.yaml', 'quantize_config.json', 'pytorch_model.bin'} & {p.name for p in path.iterdir()}
    if extra or {p.name for p in path.glob('*.safetensors')} != {
            'model-00001-of-00002.safetensors', 'model-00002-of-00002.safetensors'}:
        raise ValueError('Unexpected alternate model or chat template in base directory')


def adapter_shapes(rank: int, targets) -> dict[str, tuple[int, int]]:
    shapes = {}
    for layer in range(28):
        for target in targets:
            block = 'self_attn' if target in ('q_proj', 'k_proj', 'v_proj', 'o_proj') else 'mlp'
            prefix = f'base_model.model.model.layers.{layer}.{block}.{target}'
            in_features, out_features = SIZES[target]
            shapes[prefix + '.lora_A.weight'] = (rank, in_features)
            shapes[prefix + '.lora_B.weight'] = (out_features, rank)
    return shapes


def adapter_config(task: str) -> dict:
    rank, targets = (8, EMOTION_TARGETS) if task == 'emotion' else (64, SIZES)
    return {'peft_type': 'LORA', 'task_type': 'CAUSAL_LM', 'base_model_name_or_path': BASE_MODEL,
            'revision': BASE_REVISION, 'r': rank, 'lora_alpha': 2 * rank, 'target_modules': sorted(targets),
            'lora_dropout': 0.0, 'inference_mode': True, 'bias': 'none'}


def seal_adapter(path: Path, task: str, provenance: dict, *, trained: bool) -> None:
    write_json(path / 'adapter_config.json', adapter_config(task))
    write_json(path / 'adapter_provenance.json', {
        'task': task, 'trained': trained, 'source': provenance,
        'adapter_config_sha256': sha256(path / 'adapter_config.json'),
        'adapter_weights_sha256': sha256(path / 'adapter_model.safetensors'),
    })


def verify_adapter(path: Path, task: str, *, fixture: bool = False) -> None:
    from safetensors import safe_open

    expected = adapter_config(task)
    config_path = path / 'adapter_config.json'
    weights = path / 'adapter_model.safetensors'
    config = json.loads(config_path.read_text())
    manifest = json.loads((path / 'adapter_provenance.json').read_text())
    if config != expected or manifest['task'] != task or manifest['trained'] is not (not fixture):
        raise ValueError(f'Invalid {task} adapter configuration or training status')
    if fixture and (task != 'emotion' or manifest['source'] != {'kind': 'zero_compatibility_fixture'}):
        raise ValueError('Only the explicit zero classifier fixture can be previewed')
    if not fixture and task == 'emotion':
        result_file = path.parent / 'training_result.json'
        result = json.loads(result_file.read_text())
        if (sha256(result_file) != manifest['source']['training_result_sha256']
                or result['status'] != 'completed' or result['task'] != 'four_class_emotion'
                or result['base_revision'] != BASE_REVISION
                or result['adapter_weights_sha256'] != manifest['adapter_weights_sha256']):
            raise ValueError('Classifier training result does not match its weights')
    if (sha256(config_path) != manifest['adapter_config_sha256']
            or sha256(weights) != manifest['adapter_weights_sha256']):
        raise ValueError(f'{task} adapter hash mismatch')
    shapes = adapter_shapes(config['r'], config['target_modules'])
    with safe_open(weights, framework='np') as tensors:
        if set(tensors.keys()) != shapes.keys() or any(
            tuple(tensors.get_slice(name).get_shape()) != shape
            or tensors.get_slice(name).get_dtype() != 'F32' for name, shape in shapes.items()
        ):
            raise ValueError(f'{task} adapter tensor names, shapes or dtype do not match')
