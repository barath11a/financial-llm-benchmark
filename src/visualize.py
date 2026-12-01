"""
src/visualize.py

Read results/summary.csv and results/scores.csv and save the result
figures to figures/. Missing runs are skipped with a warning.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
DPI = 150

MAIN = ["gpt-oss-120b-thinking-high_arc", "GLM-5.3-thinking-high_arc",
        "DeepSeek-V4.1-Flash_arc"]
ABLATION = [  # (family, low run, high run)
    ("gpt-oss-120b", "gpt-oss-120b-thinking-low_arc", "gpt-oss-120b-thinking-high_arc"),
    ("DeepSeek-V4.1-Flash", "DeepSeek-V4.1-Flash-thinking-low_arc", "DeepSeek-V4.1-Flash_arc"),
]
ALL_RUNS = MAIN + [ABLATION[0][1], ABLATION[1][1]]

# Categorical slots 1-3 (fixed order), text and grid inks, blue sequential steps
SERIES = ["#257de0", "#f47230", "#00b894"]
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
LOW, HIGH = "#84b9f3", "#1757ac"
MISS = "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": TEXT_2, "axes.labelcolor": TEXT,
    "xtick.color": TEXT_2, "ytick.color": TEXT_2, "text.color": TEXT,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID,
    "axes.axisbelow": True, "legend.frameon": False,
})


def label(run):
    """Model name as it appears in the run name."""
    return run.removesuffix("_arc")


def present(runs, available, chart):
    keep = [r for r in runs if r in available]
    for r in runs:
        if r not in available:
            print(f"WARNING: {chart}: run {r} not found, skipped")
    return keep


def pct_axis(ax, axis="y"):
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(PercentFormatter(1.0))
    (ax.set_ylim if axis == "y" else ax.set_xlim)(0, 1.08)


def bar_labels(ax, bars, fmt="{:.0%}"):
    for b in bars:
        ax.annotate(fmt.format(b.get_height()),
                    (b.get_x() + b.get_width() / 2, b.get_height()),
                    xytext=(0, 2), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8, color=TEXT_2)


def save(fig, name):
    path = FIGURES / name
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"saved {path.relative_to(ROOT)}")


def main_comparison(summary):
    runs = present(MAIN, summary.index, "main_comparison")
    if not runs:
        return
    metrics = [("answer_accuracy", "Answer accuracy"),
               ("operand_grounding", "Operand grounding"),
               ("hallucination_rate", "Hallucination rate"),
               ("arith_consistency", "Arithmetic consistency")]
    x = np.arange(len(metrics))
    w = 0.8 / len(runs)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, run in enumerate(runs):
        vals = [summary.loc[run, m] for m, _ in metrics]
        bars = ax.bar(x + (i - (len(runs) - 1) / 2) * w, vals, w * 0.92,
                      color=SERIES[i], label=label(run))
        bar_labels(ax, bars)
    ax.set_xticks(x, [name for _, name in metrics])
    ax.set_ylabel("Share of scored questions / operands")
    pct_axis(ax)
    ax.set_title("Main comparison, high reasoning effort (39 scored questions)",
                 loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=len(runs))
    save(fig, "main_comparison.png")


def accuracy_vs_grounding(scores):
    runs = present(MAIN, set(scores["run"]), "accuracy_vs_grounding")
    if not runs:
        return
    fig, axes = plt.subplots(1, len(runs), figsize=(4 * len(runs), 3.8),
                             squeeze=False)
    cmap = matplotlib.colormaps["Blues"]
    for ax, run in zip(axes[0], runs):
        d = scores[scores["run"] == run]
        grid = np.array([
            [((d.answer_correct) & (d.all_operands_grounded)).sum(),
             ((d.answer_correct) & (~d.all_operands_grounded)).sum()],
            [((~d.answer_correct) & (d.all_operands_grounded)).sum(),
             ((~d.answer_correct) & (~d.all_operands_grounded)).sum()],
        ])
        ax.imshow(grid, cmap=cmap, vmin=0, vmax=len(d) * 1.15)
        for (i, j), n in np.ndenumerate(grid):
            ax.text(j, i, str(n), ha="center", va="center", fontsize=14,
                    color="white" if n > len(d) * 0.6 else TEXT)
        ax.set_xticks([0, 1], ["Yes", "No"])
        ax.set_yticks([0, 1], ["Right", "Wrong"])
        ax.set_xlabel("All reference operands grounded")
        ax.set_ylabel("Final answer")
        ax.set_title(label(run), fontsize=10)
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle("Answer correctness vs. operand grounding (question counts)",
                 x=0.02, ha="left")
    fig.tight_layout()
    save(fig, "accuracy_vs_grounding.png")


def reasoning_ablation(summary):
    pairs = [(f, lo, hi) for f, lo, hi in ABLATION
             if present([lo, hi], summary.index, "reasoning_ablation") == [lo, hi]]
    if not pairs:
        return
    metrics = [("answer_accuracy", "Answer accuracy"),
               ("hallucination_rate", "Hallucination rate")]
    fig, axes = plt.subplots(1, len(metrics), figsize=(9, 4), sharey=True)
    x = np.arange(len(pairs))
    w = 0.36
    for ax, (m, name) in zip(axes, metrics):
        lo = ax.bar(x - w / 2, [summary.loc[p[1], m] for p in pairs], w * 0.92,
                    color=LOW, label="Low effort")
        hi = ax.bar(x + w / 2, [summary.loc[p[2], m] for p in pairs], w * 0.92,
                    color=HIGH, label="High effort")
        bar_labels(ax, lo)
        bar_labels(ax, hi)
        ax.set_xticks(x, [p[0] for p in pairs])
        ax.set_title(name, loc="left", fontsize=10)
        pct_axis(ax)
    axes[0].set_ylabel("Share of scored questions / operands")
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.05, -0.1), ncol=2)
    fig.suptitle("Reasoning effort ablation: low vs. high", x=0.02, ha="left")
    fig.tight_layout()
    save(fig, "reasoning_ablation.png")


def cost(summary):
    runs = present(ALL_RUNS, summary.index, "cost")
    if not runs:
        return
    # Two measures with different units: two panels, never a second y-axis
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    names = [label(r) for r in runs]
    for ax, (m, title, fmt) in zip(axes, [
            ("mean_completion_tokens", "Mean completion tokens per question", "{:,.0f}"),
            ("mean_duration_s", "Mean seconds per question", "{:.1f}s")]):
        vals = summary.loc[runs, m]
        bars = ax.barh(names, vals, 0.6, color=SERIES[0])
        for b, v in zip(bars, vals):
            ax.annotate(fmt.format(v), (v, b.get_y() + b.get_height() / 2),
                        xytext=(3, 0), textcoords="offset points",
                        va="center", fontsize=8, color=TEXT_2)
        ax.invert_yaxis()
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_xlabel("Tokens" if "tokens" in m else "Seconds")
        ax.grid(axis="x", color=GRID)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, vals.max() * 1.18)
    axes[1].set_yticklabels([])
    fig.suptitle("Cost per run (all 39 scored questions)", x=0.02, ha="left")
    fig.tight_layout()
    save(fig, "cost.png")


def per_question_heatmap(scores):
    runs = present(ALL_RUNS, set(scores["run"]), "per_question_heatmap")
    if not runs:
        return
    piv = (scores[scores["run"].isin(runs)]
           .assign(q=lambda d: d["company"] + "  " + d["financebench_id"]
                   .str.replace("financebench_id_", ""))
           .pivot_table(index="q", columns="run", values="answer_correct",
                        aggfunc="first"))
    piv = piv[runs]
    piv = piv.loc[piv.astype(float).mean(axis=1).sort_values(kind="stable").index]
    fig, ax = plt.subplots(figsize=(7.5, 0.24 * len(piv) + 1.8))
    ax.imshow(piv.astype(float).values, cmap=ListedColormap([MISS, SERIES[0]]),
              vmin=0, vmax=1, aspect="auto", interpolation="nearest")
    ax.set_xticks(range(len(runs)), [label(r) for r in runs], rotation=30, ha="right")
    ax.set_yticks(range(len(piv)), piv.index, fontsize=7)
    ax.set_xticks(np.arange(len(runs) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(piv) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.grid(which="major", visible=False)
    ax.tick_params(which="minor", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("Run")
    ax.set_ylabel("Question (hardest at top)")
    ax.set_title("Per-question correctness", loc="left")
    ax.legend(handles=[Patch(color=SERIES[0], label="Correct"),
                       Patch(color=MISS, label="Incorrect")],
              loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    save(fig, "per_question_heatmap.png")


def main():
    FIGURES.mkdir(exist_ok=True)
    summary = pd.read_csv(RESULTS / "summary.csv", index_col="run")
    scores = pd.read_csv(RESULTS / "scores.csv")
    main_comparison(summary)
    accuracy_vs_grounding(scores)
    reasoning_ablation(summary)
    cost(summary)
    per_question_heatmap(scores)


if __name__ == "__main__":
    main()
