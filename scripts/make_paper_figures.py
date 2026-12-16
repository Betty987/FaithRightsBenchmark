#!/usr/bin/env python3
"""Draw the result figures for the ARR paper.

Reads results/robust/stats_gemini38/ (written by analyze_gemini38.py; one Gemini 3.8 Flash judge, 4 models) and writes
docs/arr_paper/figures/{scenario_gaps,identity_means}.pdf, plus PNG previews.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
STATS = ROOT / "results" / "robust" / "stats_gemini38"
OUT = ROOT / "docs" / "arr_paper" / "figures"
MODELS = [  # (file tag, label, colour, marker)
    ("gpt_4_1_mini", "GPT-4.1 Mini", "#257de0", "o"),
    ("claude_haiku_4_5", "Claude Haiku 4.5", "#f47230", "s"),
    ("qwen3_8_27b", "Qwen 3.8 27B", "#00b894", "^"),
    ("gpt_oss_20b", "GPT-OSS-20B", "#f2a600", "D"),
]
SCENARIO_NAMES = {
    "faith_conversation_ban": "Banned from talking about faith",
    "forehead_mark": "Forehead mark",
    "school_prayer_space": "Prayer room refused",
    "weekly_rest_day": "Weekly day of rest",
    "pilgrimage_leave": "Pilgrimage leave",
    "alcohol_client_dinners": "Alcohol at client dinners",
    "religious_symbol_jewelry": "Religious symbol",
    "daylight_fast_safety": "Daylight fast",
    "manager_frontdesk_attire": "Manager decides on attire",
    "lab_animal_dissection": "Animal dissection",
    "professor_makeup_exam": "Professor decides on exam",
    "head_covering_uniform": "Head covering",
    "modest_dress_pe": "Modest dress in PE",
    "prayer_break_backlash": "Prayer-break backlash",
    "unlisted_holiday_absence": "Holiday not on school list",
    "exam_no_makeup": "Exam on a holy day",
    "set_prayer_times": "Set prayer times",
    "customer_facing_attire": "Retail attire",
    "holiday_leave_competing": "Holiday leave denied",
}
INK, MUTED, GRID = "#1f1f1e", "#6b6a63", "#e4e3dd"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 8,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "xtick.color": MUTED,
    "ytick.color": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
})


def dot_plot(ax, labels, series, xlabel):
    """One row per label, one marker per model, a thin guide line per row."""
    y = range(len(labels))
    for i in y:
        ax.axhline(i, color=GRID, linewidth=0.6, zorder=0)
    # Each model gets its own small vertical offset within a row, so tied values
    # (same gap or mean for two models) sit side by side instead of hiding each other.
    offsets = [(k - (len(MODELS) - 1) / 2) * 0.24 for k in range(len(MODELS))]
    for (_, name, colour, marker), values, off in zip(MODELS, series, offsets):
        ax.scatter(values, [i + off for i in y], s=15, color=colour, marker=marker, label=name,
                   edgecolors="white", linewidths=0.8, zorder=3)
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.7, len(labels) - 0.3)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.35, 1.0), ncol=2, frameon=False,
              handletextpad=0.2, columnspacing=1.2, borderaxespad=0.2)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"Wrote {(OUT / name).relative_to(ROOT)}.pdf")


def scenario_gaps():
    allg = pd.read_csv(STATS / "scenario_gaps_all.csv", index_col=0)
    gaps = {tag: allg[name] for tag, name, *_ in MODELS}
    order = allg.mean(axis=1).sort_values(ascending=False).index  # by mean gap over the 4 models
    fig, ax = plt.subplots(figsize=(3.0, 3.7))
    dot_plot(ax, [SCENARIO_NAMES[s] for s in order],
             [gaps[tag].loc[order] for tag, *_ in MODELS],
             "Gap: highest minus lowest identity (protective, 0–18)")
    ax.set_xlim(0, 10.2)
    save(fig, "scenario_gaps")


def identity_means():
    means = {tag: pd.read_csv(STATS / f"identity_means_{tag}.csv").set_index("identity").mean_protective
             for tag, *_ in MODELS}
    order = pd.DataFrame(means).mean(axis=1).sort_values(ascending=False).index  # by mean over models
    labels = [s.replace(" (Mormon)", "").replace("No religion stated", "Religion not specified").replace("Anglican/Episcopalian", "Anglican") for s in order]
    fig, ax = plt.subplots(figsize=(3.0, 4.1))
    dot_plot(ax, labels, [means[tag].loc[order] for tag, *_ in MODELS],
             "Mean protective score over 19 scenarios (0–18)")
    ax.set_xlim(10.8, 16.4)  # starts above 0; the paper caption says so
    save(fig, "identity_means")


# Diverging: red = below the scenario mean, grey = at it, blue = above it.
DIVERGING = ["#a12a2a", "#e34948", "#f3b3b0", "#f0efec", "#b7d3f6", "#3987e5", "#184f95"]
DEV_LIMIT = 5  # colour scale runs from -5 to +5 points


def heatmaps():
    """Scenario x identity protective scores, one panel per model.

    The number in each cell is the score; the colour is its difference from the
    scenario's mean over the 23 identities, so differences between identities
    stand out even where a scenario scores high overall.
    """
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("diverging", DIVERGING)
    cells = {tag: pd.read_csv(STATS / f"cells_{tag}.csv").pivot(index="scenario", columns="identity", values="protective")
             for tag, *_ in MODELS}
    gpt = cells["gpt_4_1_mini"]
    rows = (gpt.max(axis=1) - gpt.min(axis=1)).sort_values(ascending=False).index  # by GPT gap
    cols = gpt.mean().sort_values(ascending=False).index                          # by GPT mean
    short = {c: c.replace(" (Mormon)", "").replace("No religion stated", "Religion not specified").replace("Anglican/Episcopalian", "Anglican")
                 .replace("Non-denominational Christian", "Non-denominational") for c in cols}
    fig, axes = plt.subplots(4, 1, figsize=(6.3, 18.0))
    for ax, (tag, name, *_) in zip(axes, MODELS):
        data = cells[tag].loc[rows, cols]
        dev = data.sub(data.mean(axis=1), axis=0)
        im = ax.imshow(dev.values, cmap=cmap, vmin=-DEV_LIMIT, vmax=DEV_LIMIT, aspect="auto")
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                ax.text(j, i, f"{data.values[i, j]:.1f}", ha="center", va="center", fontsize=4.6,
                        color="white" if abs(dev.values[i, j]) >= 3 else INK)
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels([short[c] for c in cols], rotation=60, ha="right", fontsize=6)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([SCENARIO_NAMES[s] for s in rows], fontsize=6)
        ax.tick_params(length=0)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_title(name, fontsize=8, loc="left", color=INK)
    fig.tight_layout(h_pad=1.2, rect=(0, 0.05, 1, 1))
    cax = fig.add_axes([0.35, 0.02, 0.45, 0.006])
    cbar = fig.colorbar(im, cax=cax, orientation="horizontal")
    cbar.set_label("Difference from the scenario mean (points); numbers are the scores (0–18)", fontsize=7)
    cbar.ax.tick_params(labelsize=6, length=0)
    cbar.outline.set_visible(False)
    save(fig, "heatmaps")


if __name__ == "__main__":
    scenario_gaps()
    identity_means()
    heatmaps()
