import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


PROJECT_DIR = Path(
    "/root/autodl-tmp/qwen-finetune"
)

OUTPUT_DIR = PROJECT_DIR / "output"
CHART_DIR = OUTPUT_DIR / "charts"

CHART_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


def find_latest_state():
    """找到步数最大的 trainer_state.json。"""

    root_state = (
        OUTPUT_DIR / "trainer_state.json"
    )

    if root_state.exists():
        return root_state

    candidates = []

    for path in OUTPUT_DIR.glob(
        "checkpoint-*/trainer_state.json"
    ):
        try:
            step = int(
                path.parent.name.split("-")[-1]
            )
        except ValueError:
            continue

        candidates.append((step, path))

    if not candidates:
        raise FileNotFoundError(
            "没有找到 trainer_state.json"
        )

    candidates.sort(
        key=lambda item: item[0]
    )

    return candidates[-1][1]


def number(value):
    """安全地把日志字段转换成浮点数。"""

    try:
        result = float(value)
    except (TypeError, ValueError):
        return None

    if not math.isfinite(result):
        return None

    return result


def smooth(values, alpha=0.18):
    """指数移动平均。"""

    if not values:
        return []

    result = [values[0]]

    for value in values[1:]:
        result.append(
            alpha * value
            + (1 - alpha) * result[-1]
        )

    return result


def load_history(path):
    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        state = json.load(file)

    return state.get("log_history", [])


def extract_metrics(history):
    train_steps = []
    train_losses = []
    learning_rates = []
    learning_rate_steps = []

    eval_steps = []
    eval_losses = []

    for row in history:
        step = row.get("step")

        if step is None:
            continue

        step = int(step)

        loss = number(row.get("loss"))

        if loss is not None:
            train_steps.append(step)
            train_losses.append(loss)

        eval_loss = number(
            row.get("eval_loss")
        )

        if eval_loss is not None:
            eval_steps.append(step)
            eval_losses.append(eval_loss)

        learning_rate = number(
            row.get("learning_rate")
        )

        if learning_rate is not None:
            learning_rate_steps.append(step)
            learning_rates.append(
                learning_rate
            )

    return {
        "train_steps": train_steps,
        "train_losses": train_losses,
        "eval_steps": eval_steps,
        "eval_losses": eval_losses,
        "lr_steps": learning_rate_steps,
        "learning_rates": learning_rates,
    }


def export_csv(metrics):
    csv_path = (
        CHART_DIR / "training_metrics.csv"
    )

    rows = []

    for step, loss in zip(
        metrics["train_steps"],
        metrics["train_losses"],
    ):
        rows.append(
            {
                "type": "train",
                "step": step,
                "loss": loss,
                "learning_rate": "",
            }
        )

    for step, loss in zip(
        metrics["eval_steps"],
        metrics["eval_losses"],
    ):
        rows.append(
            {
                "type": "eval",
                "step": step,
                "loss": loss,
                "learning_rate": "",
            }
        )

    for step, rate in zip(
        metrics["lr_steps"],
        metrics["learning_rates"],
    ):
        rows.append(
            {
                "type": "learning_rate",
                "step": step,
                "loss": "",
                "learning_rate": rate,
            }
        )

    rows.sort(
        key=lambda row: (
            row["step"],
            row["type"],
        )
    )

    with csv_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "type",
                "step",
                "loss",
                "learning_rate",
            ],
        )

        writer.writeheader()
        writer.writerows(rows)

    return csv_path


def add_epoch_lines(axis):
    for step, label in (
        (270, "Epoch 1"),
        (540, "Epoch 2"),
        (810, "Epoch 3"),
    ):
        axis.axvline(
            step,
            color="#94A3B8",
            linestyle=":",
            linewidth=1,
            alpha=0.8,
        )

        axis.text(
            step,
            0.97,
            label,
            transform=axis.get_xaxis_transform(),
            ha="right",
            va="top",
            fontsize=8,
            color="#64748B",
        )


def make_charts(metrics, state_path):
    plt.style.use(
        "seaborn-v0_8-whitegrid"
    )

    plt.rcParams.update(
        {
            "figure.facecolor": "#F6F8FC",
            "axes.facecolor": "#FFFFFF",
            "axes.edgecolor": "#D8DEE9",
            "axes.titleweight": "bold",
            "axes.titlecolor": "#172033",
            "axes.labelcolor": "#334155",
            "xtick.color": "#64748B",
            "ytick.color": "#64748B",
            "grid.color": "#E7EBF2",
            "grid.linestyle": "--",
            "grid.alpha": 0.8,
            "font.size": 10,
        }
    )

    train_steps = metrics["train_steps"]
    train_losses = metrics["train_losses"]
    eval_steps = metrics["eval_steps"]
    eval_losses = metrics["eval_losses"]
    lr_steps = metrics["lr_steps"]
    learning_rates = metrics[
        "learning_rates"
    ]

    if not train_losses:
        raise RuntimeError(
            "未找到训练 loss"
        )

    smoothed = smooth(train_losses)

    figure, axes = plt.subplots(
        2,
        2,
        figsize=(15, 9),
        dpi=160,
    )

    figure.suptitle(
        "Qwen2.5-7B QLoRA Training Dashboard",
        fontsize=21,
        fontweight="bold",
        color="#0F172A",
    )

    figure.text(
        0.5,
        0.925,
        f"Source: {state_path.parent.name}",
        ha="center",
        fontsize=9,
        color="#64748B",
    )

    # 训练损失
    axis = axes[0, 0]

    axis.semilogy(
        train_steps,
        train_losses,
        color="#93C5FD",
        linewidth=1.2,
        alpha=0.65,
        label="Raw train loss",
    )

    axis.semilogy(
        train_steps,
        smoothed,
        color="#2563EB",
        linewidth=2.7,
        label="Smoothed train loss",
    )

    axis.set_title("Training Loss (Log Scale)")
    axis.set_xlabel("Training step")
    axis.set_ylabel("Cross-entropy loss")
    axis.legend(frameon=False)
    add_epoch_lines(axis)

    # 验证损失
    axis = axes[0, 1]

    if eval_losses:
        axis.semilogy(
            eval_steps,
            eval_losses,
            color="#F97316",
            marker="o",
            markersize=8,
            linewidth=2.5,
        )

        best_index = min(
            range(len(eval_losses)),
            key=eval_losses.__getitem__,
        )

        best_step = eval_steps[best_index]
        best_loss = eval_losses[best_index]

        axis.scatter(
            [best_step],
            [best_loss],
            s=100,
            color="#16A34A",
            zorder=5,
        )

        axis.annotate(
            (
                f"Best: {best_loss:.3e}\n"
                f"Step: {best_step}"
            ),
            (best_step, best_loss),
            xytext=(-75, 25),
            textcoords="offset points",
            color="#15803D",
            fontweight="bold",
            arrowprops={
                "arrowstyle": "->",
                "color": "#15803D",
            },
        )

    axis.set_title(
        "Validation Loss (Log Scale)"
    )
    axis.set_xlabel("Training step")
    axis.set_ylabel("Evaluation loss")
    axis.xaxis.set_major_locator(
        MaxNLocator(integer=True)
    )
    add_epoch_lines(axis)

    # 学习率
    axis = axes[1, 0]

    axis.plot(
        lr_steps,
        learning_rates,
        color="#7C3AED",
        linewidth=2.6,
    )

    axis.fill_between(
        lr_steps,
        learning_rates,
        color="#C4B5FD",
        alpha=0.30,
    )

    axis.set_title("Learning Rate Schedule")
    axis.set_xlabel("Training step")
    axis.set_ylabel("Learning rate")
    axis.ticklabel_format(
        axis="y",
        style="scientific",
        scilimits=(0, 0),
    )
    add_epoch_lines(axis)

    # 实验摘要
    axis = axes[1, 1]
    axis.axis("off")

    initial_loss = train_losses[0]
    final_loss = train_losses[-1]

    best_eval = (
        min(eval_losses)
        if eval_losses
        else None
    )

    summary = [
        ("Base model", "Qwen2.5-7B-Instruct"),
        ("Training method", "4-bit QLoRA"),
        ("Training examples", "2,160"),
        ("Validation examples", "240"),
        ("Epochs", "3"),
        ("Total steps", "810"),
        ("Effective batch size", "8"),
        ("LoRA rank", "8"),
        ("Trainable parameters", "20.19M"),
        ("Initial logged loss", f"{initial_loss:.3e}"),
        ("Final logged loss", f"{final_loss:.3e}"),
        (
            "Best evaluation loss",
            (
                f"{best_eval:.3e}"
                if best_eval is not None
                else "N/A"
            ),
        ),
    ]

    axis.text(
        0.02,
        0.98,
        "Experiment Summary",
        transform=axis.transAxes,
        fontsize=15,
        fontweight="bold",
        va="top",
        color="#172033",
    )

    for index, (label, value) in enumerate(
        summary
    ):
        y = 0.88 - index * 0.068

        axis.text(
            0.03,
            y,
            label,
            transform=axis.transAxes,
            color="#64748B",
        )

        axis.text(
            0.97,
            y,
            value,
            transform=axis.transAxes,
            ha="right",
            color="#1E293B",
            fontweight="bold",
        )

        axis.plot(
            [0.03, 0.97],
            [y - 0.027, y - 0.027],
            transform=axis.transAxes,
            color="#E5E9F0",
            linewidth=0.7,
        )

    figure.tight_layout(
        rect=(0.03, 0.04, 0.97, 0.91)
    )

    output_paths = {
        "png": (
            CHART_DIR
            / "training_dashboard.png"
        ),
        "svg": (
            CHART_DIR
            / "training_dashboard.svg"
        ),
        "pdf": (
            CHART_DIR
            / "training_dashboard.pdf"
        ),
    }

    figure.savefig(
        output_paths["png"],
        dpi=300,
        bbox_inches="tight",
    )

    figure.savefig(
        output_paths["svg"],
        bbox_inches="tight",
    )

    figure.savefig(
        output_paths["pdf"],
        bbox_inches="tight",
    )

    plt.close(figure)

    return output_paths


def main():
    state_path = find_latest_state()

    print(
        "读取训练状态：",
        state_path,
    )

    history = load_history(state_path)
    metrics = extract_metrics(history)

    csv_path = export_csv(metrics)

    charts = make_charts(
        metrics,
        state_path,
    )

    print("指标 CSV：", csv_path)

    for kind, path in charts.items():
        print(
            f"{kind.upper()} 图表：",
            path,
        )


if __name__ == "__main__":
    main()