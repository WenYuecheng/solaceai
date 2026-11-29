"""Regenerate the public v3 figures with matplotlib and the released aggregate data."""
from __future__ import annotations

import json
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT / 'evidence'
FIGURES = ROOT.parents[1] / 'docs' / 'images' / 'v3'
VARIANTS = ('qwen3_1.7b_base', 'qwen3_1.7b_sft', 'qwen3_1.7b_rl')
COLORS = ('#71829c', '#836ea3', '#087f78')
INK = '#1d2b3c'
GRID = '#e0e7ee'
TOPIC_LABELS = {
    '人际': 'Relationships', '婚恋': 'Love and marriage', '家庭': 'Family',
    '心理学知识': 'Psychology', '性心理': 'Sexuality', '情绪': 'Emotion',
    '成长': 'Growth', '治疗': 'Therapy', '社会': 'Society', '职场': 'Work',
    '自我': 'Self', '行为': 'Behavior',
}


def read_json(name):
    return json.loads((EVIDENCE / name).read_text(encoding='utf-8'))


def finish(fig, name):
    fig.savefig(FIGURES / name, dpi=200, bbox_inches='tight', pad_inches=0.23, facecolor='white')
    plt.close(fig)


def plot_benchmarks(report):
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.7), layout='constrained',
                             gridspec_kw={'width_ratios': [1, 1, 2]})
    names = ('CPsyCounE', 'PsyDTCorpus')
    keys = ('cpsycoune', 'psydt')
    for ax, name, key, score, scale in zip(
        axes[:2], names, keys, ('total_score_0_9', 'four_axis_mean'), (9, 5),
    ):
        section = report[key]
        vals = [section['summaries'][v][score] for v in VARIANTS]
        bars = ax.bar(('Base', 'SFT', 'RL'), vals, color=COLORS, width=0.61)
        ax.bar_label(bars, labels=[f'{s:.2f}' for s in vals], padding=4)
        ax.set_ylim(0 if scale == 9 else 1, scale)
        if scale == 5:
            ax.set_yticks([1, 2, 3, 4, 5])
        ax.set_ylabel('Mean rubric score')
        ax.set_title(f'{name}\n{section["unique_cases"]} cases', loc='left')

    ax = axes[2]
    rows = [(name, ref, report[key]['contrasts'][f'1.7b_rl_vs_qwen3_1.7b_{ref}'])
            for name, key in zip(names, keys) for ref in ('base', 'sft')]
    labels = []
    for row, (name, ref, contrast) in enumerate(rows):
        y = 3 - row
        rate = contrast['win_rate']
        lo, hi = contrast['ci95']
        color = COLORS[-1] if ref == 'base' else COLORS[1]
        ax.errorbar(rate, y, xerr=[[rate - lo], [hi - rate]], fmt='o', color=color, capsize=4)
        ax.text(hi + 0.015, y, f'{rate:.1%}', color=color, va='center')
        labels.append(f'{name} / {ref.upper()}')
    ax.axvline(0.5, linestyle='--', color=COLORS[0], linewidth=1)
    ax.set_yticks([3, 2, 1, 0], labels)
    ax.set_xlim(0.45, 0.96)
    ax.set_ylim(-0.6, 3.6)
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlabel('RL preference rate (paired 95% CI)')
    ax.set_title('Pairwise ranking', loc='left')
    ax.xaxis.grid(True, color=GRID)
    ax.yaxis.grid(False)
    fig.suptitle('SolaceAI v3  |  Blinded benchmark results', fontweight='bold', x=0.02, ha='left')
    finish(fig, 'benchmark.png')


def plot_training(summary, steps):
    fig, (dev, rollouts) = plt.subplots(1, 2, figsize=(10.1, 3.6), layout='constrained')
    dev_steps = summary['rl_dev']
    xs = [d['step'] for d in dev_steps]
    for value, label, color in [('mean_score', 'Composite', COLORS[-1]), ('mean_perm', 'PERM', COLORS[1])]:
        dev.plot(xs, [d[value] for d in dev_steps], '-o', label=label, color=color)
    dev.axvline(60, ls='--', lw=1, color=COLORS[0])
    dev.set(xticks=xs, xlabel='RL update', ylabel='Mean reward', ylim=(0.665, 0.825))
    dev.set_title('Fixed development set (24 cases)', loc='left')
    dev.annotate('Selected: 0.7880', xy=(60, dev_steps[-1]['mean_score']), xytext=(42, 0.810),
                 arrowprops={'arrowstyle': '-', 'color': COLORS[0]}, color=COLORS[-1])
    dev.legend(loc='lower right')

    xs = [r['step'] for r in steps]
    for key, label, color in [('score_mean', 'Composite', COLORS[-1]), ('perm_mean', 'PERM', COLORS[1])]:
        vals = [r['metrics'][f'reward/{key}'] for r in steps]
        smooth = [mean(vals[max(0, i - 8):i + 1]) for i in range(len(vals))]
        rollouts.plot(xs, vals, alpha=0.16, color=color)
        rollouts.plot(xs, smooth, label=label, color=color)
    rollouts.axvline(60, ls='--', lw=1, color=COLORS[0])
    rollouts.set(xlabel='RL update', ylabel='Mean reward', ylim=(0.665, 0.885))
    rollouts.set_title('Training rollouts (9-step trailing mean)', loc='left')
    rollouts.legend(loc='upper left')
    fig.suptitle('SolaceAI v3  |  Single-L4 training', fontweight='bold', x=0.02, ha='left')
    finish(fig, 'training.png')


def plot_output_behavior(report, summary):
    fig, axes = plt.subplots(1, 3, figsize=(10.1, 3.4), layout='constrained')
    for ax, (key, title, label, multiplier, decimals) in zip(axes, [
        ('avg_chars', 'Response length', 'Mean characters', 1, 1),
        ('unsolicited_list_rate', 'Unsolicited lists', 'Share of responses (%)', 100, 2),
        ('truncated_count', 'Token ceiling', 'Responses at 256 tokens', 1, 0),
    ]):
        vals = [report['objective_hygiene'][v][key] * multiplier for v in VARIANTS]
        bars = ax.bar(('Base', 'SFT', 'RL'), vals, color=COLORS, width=0.61)
        ax.bar_label(bars, labels=[f'{val:.{decimals}f}' for val in vals], padding=4)
        ax.set(ylim=(0, max(vals) * 1.27), ylabel=label)
        ax.set_title(title, loc='left')
    fig.suptitle('SolaceAI v3  |  Output behavior on 185 prompts', fontweight='bold', x=0.02, ha='left')
    finish(fig, 'output-behavior.png')

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.6), layout='constrained')
    for ax, name, key, scale in zip(axes, ('CPsyCounE', 'PsyDTCorpus'),
                                     ('cpsycoune', 'psydt'), ('0–9', '1–5')):
        rows = sorted(summary['benchmarks'][key]['by_topic'].items(),
                      key=lambda row: row[1]['delta_rl_base'])
        labels = [TOPIC_LABELS.get(topic, topic) for topic, _ in rows]
        values = [r['delta_rl_base'] for _, r in rows]
        ax.barh(labels, values, color=[COLORS[-1] if v >= 0 else COLORS[0] for v in values])
        ax.axvline(0, color=INK, linewidth=0.75)
        ax.set_xlabel(f'RL − Base (scale {scale})')
        ax.set_title(name, loc='left')
        ax.yaxis.grid(False)
        ax.xaxis.grid(True, color=GRID)
    fig.suptitle('SolaceAI v3  |  Quality gains by topic', fontweight='bold', x=0.02, ha='left')
    finish(fig, 'topics.png')


def main():
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 10, 'text.color': INK, 'axes.labelcolor': INK,
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#b6c6d5',
        'axes.axisbelow': True, 'axes.grid': True, 'axes.grid.axis': 'y',
        'grid.color': GRID, 'grid.linewidth': 0.65, 'xtick.color': INK, 'ytick.color': INK,
        'legend.frameon': False,
    })
    FIGURES.mkdir(parents=True, exist_ok=True)
    report = read_json('evaluation.json')
    summary = read_json('training_summary.json')
    steps = [json.loads(line) for line in (EVIDENCE / 'rl_steps.jsonl').read_text().splitlines()]
    plot_benchmarks(report)
    plot_training(summary, steps)
    plot_output_behavior(report, summary)


if __name__ == '__main__':
    main()
