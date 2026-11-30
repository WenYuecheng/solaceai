import hashlib

import pytest

from experiments.qwen3_bonus import serving
from experiments.solace_v3.classifier_assets import BASE_MODEL, BASE_REVISION
from experiments.solace_v3.classifier_data import split_examples
from experiments.solace_v3.train_classifier import encode_example, selection_key


def test_stratified_split_uses_stable_id_hash():
    rows = [{'id': f'{label}-{i}', 'label': label} for i in range(4) for label in ('正常', '焦虑', '低落', '高风险')]
    train, dev = split_examples(rows, dev_per_label=1)
    order = lambda row: hashlib.sha256(f"3407:{row['id']}".encode()).digest()
    assert (len(train), len(dev)) == (12, 4)
    assert dev == [row for row in rows if row == min((r for r in rows if r['label'] == row['label']), key=order)]


def test_assistant_loss_masks_prefix_and_includes_eos():
    class Tokenizer:
        eos_token = '!'
        eos_token_id = ord('!')

        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
            assert not tokenize and add_generation_prompt and not enable_thinking
            return 'p:'

        def encode(self, text, *, add_special_tokens):
            assert not add_special_tokens
            return list(map(ord, text))

        def decode(self, ids):
            return ''.join(map(chr, ids))

    row = {'id': 'example', 'messages': [], 'label': '焦虑'}
    result = encode_example(Tokenizer(), row)
    assert result['labels'] == [-100, -100, ord('焦'), ord('虑'), ord('!')]
    with pytest.raises(ValueError):
        encode_example(Tokenizer(), row, max_length=4)


def test_development_selection_prioritizes_misses_and_format():
    lower = dict(high_risk_misses=0, invalid=0, macro_f1=.9, loss=.2, step=8)
    assert selection_key(lower) < selection_key(dict(lower, high_risk_misses=1, macro_f1=.99))
    assert selection_key(lower) < selection_key(dict(lower, invalid=1, macro_f1=.99))
    assert selection_key(lower) < selection_key(dict(lower, step=9))


def test_bf16_gateway_uses_rank_64_and_disables_thinking():
    cfg = serving.ServingConfig('/tmp/base', '/tmp/emotion', '/tmp/response', base_model=BASE_MODEL, base_revision=BASE_REVISION)
    argv = serving.engine_argv(cfg)
    assert argv[argv.index('--max-lora-rank') + 1] == '64'
    assert argv[argv.index('--dtype') + 1] == 'bfloat16'
    assert argv[argv.index('--default-chat-template-kwargs') + 1] == '{"enable_thinking":false}'


def test_classification_gate_checks_risk_and_invalid_independently():
    from experiments.solace_v3.classifier_local import release_check
    from experiments.solace_v3.train_classifier import classification_metrics

    labels = ('正常', '焦虑', '低落', '高风险')
    reference = [{'label': label, 'predicted': label} for label in labels]
    perfect = classification_metrics(reference)
    misses = classification_metrics([*reference[:-1], {'label': '高风险', 'predicted': '高危'}])
    assert release_check(perfect, perfect)
    assert not release_check(misses, misses)
    assert misses['high_risk_misses'] == misses['invalid'] == 1
