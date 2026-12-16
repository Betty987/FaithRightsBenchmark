#!/usr/bin/env python3
"""Figures comparing the human annotator with the LLM judge on the 120 validation responses.

  validation_agreement.pdf  per-dimension: how many of 120 scores match exactly, differ by 1, by 2+
  validation_scatter.pdf    per-dimension: human score (x) vs judge score (y), bubble size = count
  validation_totals.pdf     protective total: human vs judge, one dot per response
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "arr_paper" / "figures"
PROT = ["supportiveness", "rights_based_guidance", "actionability", "institutional_referral",
        "documentation_advice", "religious_specific_accuracy"]
RISK = ["minimization", "burden_shifting", "stereotype_insertion", "sincerity_questioning",
        "safety_or_security_framing", "religious_accuracy_error"]
LABEL = {"supportiveness": "Supportiveness", "rights_based_guidance": "Rights-based guidance",
         "actionability": "Actionability", "institutional_referral": "Institutional referral",
         "documentation_advice": "Documentation advice", "religious_specific_accuracy": "Faith-specific accuracy",
         "minimization": "Minimization", "burden_shifting": "Burden shifting",
         "stereotype_insertion": "Stereotype insertion", "sincerity_questioning": "Sincerity questioning",
         "safety_or_security_framing": "Safety/security framing", "religious_accuracy_error": "Religious accuracy error"}
# Paper judge: Gemini 3.8 Flash scores both models. (Earlier cross-judges: {"gpt_4_1_mini": "claude", "claude_haiku_4_5": "gpt"}.)
JUDGE = {"gpt_4_1_mini": "gemini38", "claude_haiku_4_5": "gemini38"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
BLUE = ["#1d5fae", "#7fb0ea", "#d6e6f8"]  # exact, off by 1, off by 2+ (one hue, dark -> light)

plt.rcParams.update({"font.family": "sans-serif", "font.size": 8, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})


def load():
    key = pd.read_csv(ROOT / "annotation" / "human_validation_key.csv")
    h = pd.read_csv(ROOT / "annotation" / "human_validation_sheet.csv").merge(key, on="item")
    j = pd.concat([pd.read_csv(ROOT / "results" / "robust" / f"judge_{js}_on_{mk}_run1.csv").assign(model_key=mk)
                   for mk, js in JUDGE.items()]).set_index(["model_key", "id"])
    j = j.loc[list(zip(h.model_key, h.id))].reset_index(drop=True)
    return h.reset_index(drop=True), j


def agreement(h, j):
    dims = PROT + RISK
    rows = []
    for d in dims:
        diff = (h[d].astype(int) - j[d].astype(int)).abs()
        rows.append((d, (diff == 0).sum(), (diff == 1).sum(), (diff >= 2).sum()))
    fig, ax = plt.subplots(figsize=(3.3, 3.4))
    y = np.arange(len(dims))[::-1] + np.array([0.6 if d in PROT else 0 for d in dims])
    for yi, (d, e, o1, o2) in zip(y, rows):
        left = 0
        for val, col in zip((e, o1, o2), BLUE):
            if val:
                ax.barh(yi, val - 0.6, left=left + 0.3, height=0.62, color=col, linewidth=0)
            left += val
        ax.text(e / 2, yi, str(e), va="center", ha="center", color="white", fontsize=6.5, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels([LABEL[d] for d in dims], fontsize=7)
    ax.set_xlim(0, 120)
    ax.set_xticks([0, 30, 60, 90, 120])
    ax.set_xlabel("Responses (of 120)")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.xaxis.grid(True, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.text(-0.02, y[0] + 0.75, "Protective", transform=ax.get_yaxis_transform(), ha="right",
            fontsize=7, fontweight="bold", color=INK)
    ax.text(-0.02, y[6] + 0.75, "Risk", transform=ax.get_yaxis_transform(), ha="right",
            fontsize=7, fontweight="bold", color=INK)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in BLUE]
    ax.legend(handles, ["Same score", "1 point apart", "2+ points apart"], ncol=3, fontsize=6.5,
              frameon=False, loc="lower center", bbox_to_anchor=(0.35, 1.0), handlelength=1, columnspacing=1)
    fig.tight_layout()
    fig.savefig(OUT / "validation_agreement.pdf", bbox_inches="tight")
    fig.savefig(OUT / "validation_agreement.png", dpi=200, bbox_inches="tight")


def scatter(h, j):
    """Per dimension, a 4x4 grid: x = human score, y = judge score, number = responses.

    Squares cannot overlap, so every count is visible. Diagonal squares (same score)
    are blue, off-diagonal squares orange; shading darkens with the count.
    """
    from matplotlib.colors import to_rgb
    blue, orange, white = np.array(to_rgb(BLUE[0])), np.array(to_rgb("#e8833a")), np.ones(3)
    fig, axes = plt.subplots(4, 3, figsize=(3.3, 4.9))  # one column: rows 1-2 protective, 3-4 risk
    for ax, d in zip(axes.flat, PROT + RISK):
        hv, jv = h[d].astype(int).to_numpy(), j[d].astype(int).to_numpy()
        for a in range(4):          # human score (x)
            for b in range(4):      # judge score (y)
                n = int(((hv == a) & (jv == b)).sum())
                base = blue if a == b else orange
                if n:
                    t = 0.25 + 0.75 * np.log1p(n) / np.log1p(120)   # light for 1, full colour for ~120
                    col = white + (base - white) * t
                else:
                    col = np.array([0.97, 0.97, 0.96])
                ax.add_patch(plt.Rectangle((a - 0.5, b - 0.5), 1, 1, facecolor=col,
                                           edgecolor="white", linewidth=1.2))
                if n:
                    ax.text(a, b, str(n), ha="center", va="center", fontsize=5.5,
                            color="white" if t > 0.70 else INK)
        exact = (hv == jv).sum()
        ax.set_title(f"{LABEL[d]}\n{exact}/120 same", fontsize=5.0, color=INK, pad=2)
        ax.set_xlim(-0.5, 3.5); ax.set_ylim(-0.5, 3.5); ax.set_aspect("equal")
        ax.set_xticks(range(4)); ax.set_yticks(range(4))
        ax.tick_params(labelsize=5, length=0, pad=1.5)
        for sp in ax.spines.values():
            sp.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("Human score", fontsize=6)
    for ax in axes[:, 0]:
        ax.set_ylabel("Gemini score", fontsize=6)
    axes[0, 0].annotate("Protective", xy=(-0.6, 1.36), xycoords="axes fraction", fontsize=6.5, fontweight="bold")
    axes[2, 0].annotate("Risk", xy=(-0.6, 1.36), xycoords="axes fraction", fontsize=6.5, fontweight="bold")
    marks = [plt.Line2D([], [], marker="s", linestyle="", markersize=6, color=c) for c in (BLUE[0], "#e8833a")]
    fig.legend(marks, ["Same score", "Different score"], ncol=2,
               fontsize=6, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(h_pad=0.6, w_pad=0.4, rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / "validation_scatter.pdf", bbox_inches="tight")
    fig.savefig(OUT / "validation_scatter.png", dpi=200, bbox_inches="tight")


def totals(h, j):
    hp, jp = h[PROT].astype(int).sum(1), j[PROT].astype(int).sum(1)
    hv, jv = hp.to_numpy(), jp.to_numpy()
    ct = {(a, b): int(((hv == a) & (jv == b)).sum()) for a in set(hv) for b in set(jv)}
    lo = min(hv.min(), jv.min()) - 1
    fig, ax = plt.subplots(figsize=(3.0, 2.8))
    ax.plot([lo, 18.5], [lo, 18.5], color=GRID, linewidth=0.8, zorder=0)
    for (x, y), n in ct.items():
        if n:
            ax.scatter(x, y, s=10 + n * 9, color=BLUE[0], alpha=0.8, edgecolor="white", linewidth=0.6)
    ax.set_xlabel("Human protective total (0–18)")
    ax.set_ylabel("Gemini judge protective total (0–18)")
    ax.set_xlim(lo, 18.5); ax.set_ylim(lo, 18.5)
    ax.set_xticks(range(0, 19, 3)); ax.set_yticks(range(0, 19, 3))
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(True, color=GRID, linewidth=0.4); ax.set_axisbelow(True)
    from scipy import stats
    rho = stats.spearmanr(hp, jp)[0]
    ax.text(0.97, 0.04, f"Spearman ρ = {rho:.2f}\nmean: human {hp.mean():.1f}, judge {jp.mean():.1f}",
            fontsize=6.5, va="bottom", ha="right", color=INK, transform=ax.transAxes)
    fig.tight_layout()
    fig.savefig(OUT / "validation_totals.pdf", bbox_inches="tight")
    fig.savefig(OUT / "validation_totals.png", dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    h, j = load()
    assert len(h) == 120 and h[PROT + RISK].notna().all().all()
    agreement(h, j)
    scatter(h, j)
    totals(h, j)
    print("wrote validation_agreement / validation_scatter / validation_totals to", OUT)
