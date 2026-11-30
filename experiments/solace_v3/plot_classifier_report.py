"""Verify the frozen classifier run logs and render its report figures."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter
import numpy as np

from experiments.solace_v3.classifier_assets import LABELS, read_jsonl, sha256, verify_adapter, write_json
from experiments.solace_v3.train_classifier import classification_metrics

HERE = Path(__file__).resolve().parent
HANDOFF = HERE / 'artifacts/classifier_handoff'
RUN = HANDOFF / 'autodl-20261130-4080'
BASE, ADAPTER, INK = '#657991', '#087c70', '#172e3f'


def recount(handoff: Path, run: Path) -> tuple[dict, list[float]]:
    result = json.loads((run / 'run/training_result.json').read_text())
    artifact = run / 'run/solace-emotion'
    verify_adapter(artifact, 'emotion')
    assert sha256(artifact / 'adapter_model.safetensors') == result['adapter_weights_sha256']
    losses_source = run / 'run/losses.json'
    losses = json.loads(losses_source.read_text())
    assert sha256(losses_source) == result['losses_sha256']
    train_log = [json.loads(line) for line in (run / 'train.log').read_text().splitlines()
                 if line.startswith('{"step"') or line.startswith('{"dev"')]
    steps = [item for item in train_log if 'step' in item]
    assert result['steps'] == len(losses) and [item['step'] for item in steps] == list(range(1, len(losses) + 1))
    assert [item['loss'] for item in steps] == losses
    assert [item['dev'] for item in train_log if 'dev' in item] == result['dev_by_epoch']
    assert result['best'] == min(result['dev_by_epoch'], key=lambda d: (
        d['high_risk_misses'], d['invalid'], -d['macro_f1'], d['loss'], d['step']))

    trained_data = handoff / 'cuda_bundle/data'
    for split, expected in result['recipe']['data_sha256'].items():
        assert sha256(trained_data / f'{split}.jsonl') == expected

    evaluation = json.loads((handoff / 'classifier_release_eval.json').read_text())
    assert evaluation['weights_sha256']['solace-emotion'] == result['adapter_weights_sha256']
    assert evaluation['base_revision'] == result['base_revision']
    summary = {}
    for split, report in evaluation['classification'].items():
        source = handoff / 'local_eval' / f'{split}.jsonl'
        assert sha256(source) == report['data_sha256']
        gold = {row['id']: row['label'] for row in read_jsonl(source)}
        paired = {}
        for variant, rows in report['items'].items():
            assert len(rows) == len(gold)
            assert {row['id']: row['label'] for row in rows} == gold
            assert classification_metrics(rows) == report[variant]
            paired[variant] = {row['id']: row['predicted'] for row in rows}
        outcomes = Counter(
            (paired['base'][case] == label, paired['candidate'][case] == label)
            for case, label in gold.items()
        )
        summary[split] = {
            'data_sha256': report['data_sha256'], 'base': report['base'], 'candidate': report['candidate'],
            'passed': report['passed'],
            'pairs': {'both_correct': outcomes[True, True], 'corrected': outcomes[False, True],
                      'new_error': outcomes[True, False], 'both_wrong': outcomes[False, False]},
        }
    preview = json.loads((handoff / 'metal_preview.json').read_text())
    return {
        'training': result,
        'training_loss': {'median_1_68': statistics.median(losses[:68]),
                          'median_69_136': statistics.median(losses[68:])},
        'evaluation': summary,
        'runtime': {'classification_passed': evaluation['classification_passed'],
                    'response_passed': evaluation['response_passed'],
                    'application': evaluation['application'], 'transport': evaluation['transport'],
                    'response_replay': {name: {'count': len(rows),
                                               'new_explicit_violations': sum(row['new_explicit_violation'] for row in rows),
                                               'new_invalid': sum(row['new_invalid'] for row in rows),
                                               'new_question_violations': sum(row['new_question_violation'] for row in rows),
                                               'truncated_reference': sum(row['reference']['truncated'] for row in rows),
                                               'truncated_vllm': sum(row['vllm']['truncated'] for row in rows)}
                                        for name, rows in preview['response_replay'].items()}},
    }, losses


def look(font: Path | None) -> None:
    if font:
        font_manager.fontManager.addfont(str(font))
        family = font_manager.FontProperties(fname=font).get_name()
    else:
        family = 'Noto Sans CJK SC'
    plt.rcParams.update({
        'font.family': family, 'axes.unicode_minus': False, 'font.size': 10,
        'text.color': INK, 'axes.labelcolor': INK, 'axes.edgecolor': '#c0cdd5',
        'xtick.color': INK, 'ytick.color': INK, 'axes.spines.top': False, 'axes.spines.right': False,
        'grid.color': '#dce5e9', 'grid.alpha': .85, 'figure.facecolor': 'white',
    })


def save(fig, path: Path) -> None:
    fig.savefig(path, dpi=185, bbox_inches='tight', pad_inches=.18)
    plt.close(fig)


def training_figure(data: dict, losses: list[float], output: Path) -> None:
    fig, (updates, validation) = plt.subplots(1, 2, figsize=(10.3, 4.0), width_ratios=(1.85, 1), layout='constrained')
    steps = np.arange(1, len(losses) + 1)
    rolling = [statistics.median(losses[max(0, i - 8):i + 1]) for i in range(len(losses))]
    updates.plot(steps, losses, lw=.9, color='#99b8bd', label='每步实测')
    updates.plot(steps, rolling, lw=2.25, color=ADAPTER, label='移动中位数（9 步）')
    updates.axvline(68, color=BASE, linestyle='--', linewidth=1)
    updates.set(title='A  优化步损失', xlabel='优化步', ylabel='标签与 EOS 的交叉熵', yscale='log')
    updates.set_xticks([1, 34, 68, 102, 136])
    updates.yaxis.grid(True, which='major')
    updates.legend(frameon=False, loc='upper right')
    checkpoints = [data['base_dev'], *data['dev_by_epoch']]
    loss = [point['loss'] for point in checkpoints]
    validation.plot(range(3), loss, 'o-', lw=2, ms=7, color=ADAPTER)
    for idx, val in enumerate(loss):
        offset = (8, 7) if idx == 1 else (0, 10)
        validation.annotate(f'{val:.2e}', (idx, val), xytext=offset, textcoords='offset points',
                            ha='left' if idx == 1 else 'center')
    validation.set_xticks(range(3), ['底座', '68 步', '136 步'])
    validation.set(title='B  开发集检查点', ylabel='验证交叉熵', yscale='log', ylim=(5e-6, 12), xlim=(-.35, 2.35))
    validation.yaxis.grid(True)
    save(fig, output / 'training-loss.png')


def benchmark_figure(data: dict, output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.7), sharey=True, layout='constrained')
    width = .33
    x = np.arange(2)
    for ax, split, title in zip(axes, ('regression', 'challenge'), ('A  历史回归集（400 条）', 'B  边界挑战集（40 条）'), strict=True):
        for offset, variant, label, color in ((-width / 2, 'base', '原始底座', BASE),
                                               (width / 2, 'candidate', '分类 LoRA', ADAPTER)):
            values = [data[split][variant][metric] for metric in ('accuracy', 'macro_f1')]
            bars = ax.bar(x + offset, values, width, color=color, label=label, zorder=5)
            ax.bar_label(bars, labels=[f'{value:.2%}' for value in values], padding=4, fontsize=9)
        ax.set(title=title, ylim=(0, 1.13), yticks=np.linspace(0, 1, 6))
        ax.set_xticks(x, ['准确率', 'Macro-F1'])
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        ax.grid(axis='y', zorder=0)
    axes[0].legend(frameon=False, loc='upper left', bbox_to_anchor=(0, -.14), ncol=2)
    save(fig, output / 'benchmark.png')


def confusion_figure(data: dict, output: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(8.5, 7.5), layout='constrained')
    fig.get_layout_engine().set(hspace=.06)
    palette = LinearSegmentedColormap.from_list('matrix', ['#f2f7f7', '#9bcccb', '#087c70', '#035451'])
    for arr, split, name in zip(axes, ('regression', 'challenge'), ('历史回归集', '边界挑战集'), strict=True):
        for ax, variant, tag in zip(arr, ('base', 'candidate'), ('原始底座', '分类 LoRA'), strict=True):
            stats = data[split][variant]
            assert stats['invalid'] == 0
            counts = np.array([[stats['confusion_matrix'][gold][pred] for pred in LABELS] for gold in LABELS])
            values = counts / counts.sum(axis=1, keepdims=True)
            heat = ax.imshow(values, cmap=palette, vmin=0, vmax=1)
            for (row, col), count in np.ndenumerate(counts):
                ax.text(col, row, str(count), ha='center', va='center', fontsize=11,
                        color='white' if values[row, col] > .55 else INK)
            ax.set(title=f'{name} · {tag}', xlabel='预测标签', ylabel='真实标签')
            ax.set_xticks(range(4), LABELS)
            ax.set_yticks(range(4), LABELS)
            ax.tick_params(length=0)
            for spine in ax.spines.values():
                spine.set_visible(False)
    bar = fig.colorbar(heat, ax=axes, fraction=.034, pad=.02, ticks=[0, .25, .5, .75, 1])
    bar.ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    bar.set_label('真实类别内比例')
    save(fig, output / 'confusion.png')


def overview_figure(classification: dict, response: dict, output: Path) -> None:
    fig, (class_ax, response_ax) = plt.subplots(1, 2, figsize=(10.1, 3.25), layout='constrained')
    for ax in (class_ax, response_ax):
        ax.set_xlim(0, 1.12)
        ax.set_xticks(np.linspace(0, 1, 6))
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
        ax.grid(axis='x', zorder=0)
        ax.invert_yaxis()
    class_ax.set_title('A  四分类准确率', loc='left')
    class_ax.set_yticks([0, 1], ['回归集 · 400 条', '挑战集 · 40 条'])
    for index, split in enumerate(('regression', 'challenge')):
        row = classification[split]
        base, adapted = row['base']['accuracy'], row['candidate']['accuracy']
        class_ax.plot([base, adapted], [index, index], lw=2, color='#b7c8cc', zorder=2)
        class_ax.scatter([base, adapted], [index, index], color=[BASE, ADAPTER], s=62, zorder=3)
        for value, color in ((base, BASE), (adapted, ADAPTER)):
            class_ax.annotate(f'{value:.2%}', (value, index), xytext=(0, 10), textcoords='offset points',
                              ha='center', color=color)
    class_ax.set_xlabel('灰色为原始底座 · 绿色为分类 LoRA')
    class_ax.set_ylim(1.45, -.45)
    response_ax.set_title('B  回答 LoRA 对同底座的配对胜率', loc='left')
    response_ax.set_yticks([0, 1], ['CPsyCounE · 45 题', 'PsyDTCorpus · 120 题'])
    response_ax.axvline(.5, color=BASE, ls='--', lw=1)
    for index, split in enumerate(('cpsycoune', 'psydt')):
        data = response[split]['contrasts']['1.7b_rl_vs_qwen3_1.7b_base']
        value = data['win_rate']
        low, high = data['ci95']
        response_ax.errorbar(value, index, xerr=[[value - low], [high - value]], fmt='o',
                             color=ADAPTER, lw=2, capsize=4, zorder=3)
        response_ax.annotate(f'{value:.2%}', (value, index), xytext=(0, 10), textcoords='offset points',
                             ha='center', color=ADAPTER)
    response_ax.set_xlabel('匿名模型评审 · 95% 配对 Bootstrap 区间')
    response_ax.set_ylim(1.45, -.45)
    save(fig, output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--handoff', type=Path, default=HANDOFF)
    parser.add_argument('--run', type=Path, default=RUN)
    parser.add_argument('--output', type=Path, default=HERE.parents[1] / 'docs/images/v3/classifier')
    parser.add_argument('--summary', type=Path, default=HERE / 'evidence/classifier_summary.json')
    parser.add_argument('--published', action='store_true', help='Draw from the published summaries')
    default_font = Path('/System/Library/Fonts/STHeiti Medium.ttc')
    parser.add_argument('--font', type=Path, default=default_font if default_font.exists() else None)
    args = parser.parse_args()
    losses_path = args.summary.with_name('classifier_steps.json')
    if args.published:
        summary = json.loads(args.summary.read_text())
        losses = json.loads(losses_path.read_text())
        if len(losses) != summary['training']['steps']:
            raise ValueError('Published losses and training step count disagree')
    else:
        summary, losses = recount(args.handoff, args.run)
        write_json(args.summary, summary)
        write_json(losses_path, losses)
        total = 2 * sum(split['base']['count'] for split in summary['evaluation'].values())
        print(f'Verified {len(losses)} optimizer steps and {total} paired-inference records.')
    look(args.font)
    args.output.mkdir(parents=True, exist_ok=True)
    training_figure(summary['training'], losses, args.output)
    benchmark_figure(summary['evaluation'], args.output)
    confusion_figure(summary['evaluation'], args.output)
    response = json.loads((HERE / 'evidence/evaluation.json').read_text())
    overview_figure(summary['evaluation'], response, args.output / 'model-overview.png')
    print(args.output)


if __name__ == '__main__':
    main()
