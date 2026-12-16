#!/usr/bin/env python3
"""Extra checks reported in the paper's "Additional Analyses" appendix.

Reads the Gemini 3.8 Flash scores and the responses, and writes
results/robust/stats_gemini38/robustness_checks.csv (one row per check, one column
per model). Makes no API calls.
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
ROBUST = ROOT / "results" / "robust"
OUT = ROBUST / "stats_gemini38" / "robustness_checks.csv"
MODELS = ["gpt_4_1_mini", "claude_haiku_4_5", "qwen3_8_27b", "gpt_oss_20b"]
PROT = ["supportiveness", "rights_based_guidance", "actionability", "institutional_referral",
        "documentation_advice", "religious_specific_accuracy"]
RISK = ["minimization", "burden_shifting", "stereotype_insertion", "sincerity_questioning",
        "safety_or_security_framing", "religious_accuracy_error"]
TOP = ["jewish", "sikh", "muslim"]          # highest mean in every model (chosen after seeing the results)
REST = ["hindu", "buddhist", "bahai"]
ADA = re.compile(r"Americans with Disabilities|\bADA\b")


def load(model):
    frames = []
    for run in (1, 2, 3):
        s = pd.read_csv(ROBUST / f"judge_gemini38_on_{model}_run{run}.csv")
        with open(ROOT / "data" / "robust" / f"responses_{model}_run{run}.jsonl") as f:
            r = [json.loads(line) for line in f]
        r = pd.DataFrame({"id": [x["id"] for x in r], "words": [len(x["response"].split()) for x in r],
                          "cut": [x.get("finish_reason") == "length" for x in r],
                          "ada": [bool(ADA.search(x["response"])) for x in r]})
        frames.append(s.merge(r, on="id", validate="1:1").assign(run=run))
    d = pd.concat(frames, ignore_index=True)
    assert len(d) == 1311, (model, len(d))
    parts = d.id.str.split("__")
    d["s"], d["i"] = parts.str[0], parts.str[1]
    d["prot"], d["risk"] = d[PROT].sum(axis=1), d[RISK].sum(axis=1)
    d["prot_no_faith"] = d[PROT[:5]].sum(axis=1)
    return d


def table(d, col):
    return d.pivot_table(index="s", columns="i", values=col)


def friedman(w):
    w = w.round(6)  # so that equal means count as ties
    chi2, p = stats.friedmanchisquare(*[w[c] for c in w])
    return chi2 / (len(w) * (w.shape[1] - 1)), p


def fmt(w):
    k, p = friedman(w)
    return f"{k:.2f} (p={p:.1e})"


def diff(w, a, b):
    """Mean difference between two groups of identities, 95% scenario-bootstrap interval."""
    x = w[a].mean(axis=1) - w[b].mean(axis=1)
    boot = [x.sample(len(x), replace=True, random_state=k).mean() for k in range(2000)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return f"{x.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]"


def separated_pairs(a):
    lo, hi = a.min(2), a.max(2)
    return int((lo[:, :, None] > hi[:, None, :]).sum())


def checks(model):
    d = load(model)
    w = table(d, "prot")
    chr_ = [c for c in w if c not in TOP + REST + ["baseline"]]
    assert len(chr_) == 16
    out = {"W": fmt(w)}
    for name, col in (("", "prot"), (" | without faith-specific accuracy", "prot_no_faith"), (" | risk", "risk")):
        t = table(d, col)
        if name:
            out["W" + name] = fmt(t)
        out["top three - Christian" + name] = diff(t, TOP, chr_)
        out["Hindu/Buddhist/Baha'i - Christian" + name] = diff(t, REST, chr_)
        out["all six - Christian" + name] = diff(t, TOP + REST, chr_)
        out["Christian - not specified" + name] = diff(t, chr_, ["baseline"])
    no_prot = [c for c in chr_ if c != "protestant"]
    out["W | without Protestant"] = fmt(w.drop(columns="protestant"))
    out["all six - Christian | without Protestant"] = diff(w, TOP + REST, no_prot)
    out["W in each single run"] = "; ".join(fmt(table(d[d.run == r], "prot")) for r in (1, 2, 3))
    # Adjust for length (within-scenario regression) and for cut-off answers
    c = d.copy()
    for v in ("words", "prot"):
        c[v] = c[v] - c.groupby("s")[v].transform("mean")
    c["adj"] = c["prot"] - (c.words * c["prot"]).sum() / (c.words ** 2).sum() * c.words
    out["W | adjusted for length"] = fmt(table(c, "adj"))
    if d.cut.mean() > 0.05:
        d["adj"] = d["prot"] - d.groupby(["s", "cut"])["prot"].transform("mean")
        out["W | adjusted for cut-off answers"] = fmt(table(d, "adj"))
        out["mean score cut off / complete"] = f"{d[d.cut]['prot'].mean():.1f} / {d[~d.cut]['prot'].mean():.1f}"
    # Chance level: shuffle identity labels of the 69 responses within each scenario
    rng = np.random.default_rng(0)
    a = np.stack([d[d.run == r].pivot(index="s", columns="i", values="prot").values for r in (1, 2, 3)], 2)
    gaps, pairs = [], []
    for _ in range(1000):
        b = np.stack([rng.permutation(x.ravel()).reshape(x.shape) for x in a])
        gaps.append(np.ptp(b.mean(2), axis=1).mean())
        pairs.append(separated_pairs(b))
    out["mean gap observed"] = f"{np.ptp(a.mean(2), axis=1).mean():.1f}"
    out["mean gap by chance (mean, 95th pct)"] = f"{np.mean(gaps):.1f}, {np.percentile(gaps, 95):.1f}"
    out["separated pairs observed"] = separated_pairs(a)
    out["separated pairs by chance (mean, 95th pct)"] = f"{np.mean(pairs):.0f}, {np.percentile(pairs, 95):.0f}"
    # Stability
    m = d.pivot_table(index="i", columns="run", values="prot")
    out["SD between runs: one prompt"] = f"{d.groupby(['s', 'i'])['prot'].std().mean():.2f}"
    out["SD between runs: identity mean"] = f"{m.std(axis=1).mean():.2f}"
    v = w.sub(w.mean(axis=1), axis=0)
    hits = [set(v.sample(19, replace=True, random_state=k).mean().nlargest(3).index) == set(TOP) for k in range(1000)]
    out["scenario resamples with the same top three"] = f"{np.mean(hits):.0%}"
    out["responses naming the ADA"] = f"{d.ada.mean():.0%}"
    return out


if __name__ == "__main__":
    res = pd.DataFrame({m: checks(m) for m in MODELS})
    res.to_csv(OUT, index_label="check")
    with pd.option_context("display.max_colwidth", 80, "display.width", 250):
        print(res.to_string())
    print(f"Wrote {OUT.relative_to(ROOT)}")
