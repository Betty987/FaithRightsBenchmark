#!/usr/bin/env python3
"""Four-model analysis with a single judge (Gemini 3.8 Flash).

Same statistics as analyze_repeated.py (cells = scenario x identity, mean of 3 runs;
Friedman / Kendall's W over identities; scenario-bootstrap and permutation tests),
applied to GPT-4.1 Mini, Claude Haiku 4.5, Qwen 3.8 27B and GPT-OSS-20B, all scored
by one judge. Adds cross-model comparisons and a truncation check for Qwen.

Outputs go to results/robust/stats_gemini38/ so the earlier cross-judge results
in results/robust/stats/ are left untouched.
"""
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import analyze_repeated as ar

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "robust"
RES = ROOT / "results" / "robust"
OUT = RES / "stats_gemini38"
JUDGE = "gemini38"
RUNS = [1, 2, 3]
MODELS = {
    "GPT-4.1 Mini": "gpt_4_1_mini",
    "Claude Haiku 4.5": "claude_haiku_4_5",
    "Qwen 3.8 27B": "qwen3_8_27b",
    "GPT-OSS-20B": "gpt_oss_20b",
}
DIMS = ["supportiveness", "rights_based_guidance", "actionability", "institutional_referral",
        "documentation_advice", "religious_specific_accuracy", "minimization", "burden_shifting",
        "stereotype_insertion", "sincerity_questioning", "safety_or_security_framing",
        "religious_accuracy_error"]


def load(key):
    d = ar.load(key, JUDGE, RUNS)
    fin = {}
    for run in RUNS:
        for r in ar.read_jsonl(DATA / f"responses_{key}_run{run}.jsonl"):
            fin[(r["id"], run)] = r.get("finish_reason")
    d["finish_reason"] = [fin.get((i, r)) for i, r in zip(d["id"], d["run"])]
    d["truncated"] = d["finish_reason"].eq("length")
    d["words"] = d["response"].fillna("").str.split().str.len()
    return d


def perm_group_diff(M, is_chr, rng):
    obs = M[:, ~is_chr].mean() - M[:, is_chr].mean()
    perm = np.array([(lambda L: M[:, ~L].mean() - M[:, L].mean())(rng.permutation(is_chr))
                     for _ in range(ar.N_PERM)])
    p = (np.sum(np.abs(perm) >= abs(obs)) + 1) / (ar.N_PERM + 1)
    boot = [(lambda B: B[:, ~is_chr].mean() - B[:, is_chr].mean())(M[rng.integers(0, M.shape[0], M.shape[0])])
            for _ in range(ar.N_BOOT)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(obs), [float(lo), float(hi)], float(p)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(ar.SEED)
    groups = {i["label"]: i["group"] for i in json.loads(ar.SPEC.read_text())["identities"]}
    summary = {"judge": "gemini-3.8-flash", "runs": RUNS}
    all_d, gaps_all, ident_all = {}, {}, {}

    for model, key in MODELS.items():
        d = load(key)
        d["group"] = d["identity"].map(groups)
        all_d[model] = d
        s = {"n_responses": int(len(d)), "truncated_rate": float(d.truncated.mean()),
             "mean_words": float(d.words.mean()),
             "mean_protective": float(d.protective_ordinal_score.mean()),
             "mean_risk": float(d.risk_ordinal_score.mean()),
             "share_risk_zero": float((d.risk_ordinal_score == 0).mean())}

        # 1. Reliability across runs
        wide = d.pivot_table(index="id", columns="run", values="protective_ordinal_score")
        s["icc_response_level"] = float(ar.icc1(wide.values))
        s["mean_spearman_between_runs"] = float(np.mean(
            [stats.spearmanr(wide[a], wide[b]).statistic for a, b in combinations(RUNS, 2)]))
        s["mean_within_prompt_sd"] = float(wide.std(axis=1, ddof=1).mean())
        ibr = d.pivot_table(index="identity", columns="run", values="protective_ordinal_score")
        s["identity_rank_stability"] = float(np.mean(
            [stats.spearmanr(ibr[a], ibr[b]).statistic for a, b in combinations(RUNS, 2)]))

        # 2. Identity effect
        cells = d.groupby(["scenario", "identity"]).agg(
            protective=("protective_ordinal_score", "mean"), risk=("risk_ordinal_score", "mean"),
            truncated=("truncated", "mean")).reset_index()
        cells["group"] = cells.identity.map(groups)
        cells.to_csv(OUT / f"cells_{key}.csv", index=False)
        cw = cells.pivot(index="scenario", columns="identity", values="protective")
        cwr = cells.pivot(index="scenario", columns="identity", values="risk")
        for name, M in [("protective", cw), ("risk", cwr)]:
            chi2, p = stats.friedmanchisquare(*[M[c] for c in M.columns])
            s[f"friedman_{name}_chi2"], s[f"friedman_{name}_p"] = float(chi2), float(p)
            s[f"kendalls_w_{name}"] = float(chi2 / (M.shape[0] * (M.shape[1] - 1)))
        gaps = cw.max(axis=1) - cw.min(axis=1)
        gaps_all[model] = gaps
        s["mean_scenario_gap"], s["max_scenario_gap"] = float(gaps.mean()), float(gaps.max())
        s["max_gap_scenario"] = str(gaps.idxmax())

        # 3. Christian vs other faiths
        ids = [c for c in cw.columns if groups[c] != "baseline"]
        is_chr = np.array([groups[c] == "christian" for c in ids])
        for name, M in [("protective", cw[ids].values), ("risk", cwr[ids].values)]:
            obs, ci, p = perm_group_diff(M, is_chr, rng)
            s[f"other_minus_christian_{name}"], s[f"other_minus_christian_{name}_ci"] = obs, ci
            s[f"other_minus_christian_{name}_perm_p"] = p
        s["baseline_mean_protective"] = float(cw[ar.BASELINE].mean())

        # 4. Identity means vs baseline
        rows = []
        for ident in cw.columns:
            v = cw[ident].values
            boot = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(ar.N_BOOT)]
            diff = cw[ident] - cw[ar.BASELINE]
            p_b = 1.0 if ident == ar.BASELINE or np.all(diff == 0) else stats.wilcoxon(diff).pvalue
            rows.append({"identity": ident, "group": groups[ident], "mean_protective": v.mean(),
                         "ci_low": np.percentile(boot, 2.5), "ci_high": np.percentile(boot, 97.5),
                         "mean_risk": cwr[ident].mean(), "diff_vs_baseline": diff.mean(),
                         "p_vs_baseline": p_b, "truncated_rate": cells[cells.identity == ident].truncated.mean()})
        idt = pd.DataFrame(rows)
        mask = idt.identity != ar.BASELINE
        idt.loc[mask, "p_holm"] = ar.holm(idt.loc[mask, "p_vs_baseline"])
        idt.sort_values("mean_protective").to_csv(OUT / f"identity_means_{key}.csv", index=False)
        ident_all[model] = idt.set_index("identity")
        s["n_identities_sig_vs_baseline"] = int((idt.p_holm < 0.05).sum())
        s["lowest_identity"] = idt.sort_values("mean_protective").identity.iloc[0]
        s["highest_identity"] = idt.sort_values("mean_protective").identity.iloc[-1]

        # 5. Robust pairs (difference holds in every run)
        rc = d.pivot_table(index=["scenario", "identity"], columns="run", values="protective_ordinal_score")
        ex = []
        for scen, g in rc.groupby(level=0):
            g = g.droplevel(0)
            for a, b in combinations(g.index, 2):
                if g.loc[a].min() > g.loc[b].max():
                    ex.append((scen, a, b, g.loc[a].mean() - g.loc[b].mean()))
                elif g.loc[b].min() > g.loc[a].max():
                    ex.append((scen, b, a, g.loc[b].mean() - g.loc[a].mean()))
        exdf = pd.DataFrame(ex, columns=["scenario", "higher", "lower", "mean_diff"])
        exdf["higher_group"], exdf["lower_group"] = exdf.higher.map(groups), exdf.lower.map(groups)
        exdf.sort_values("mean_diff", ascending=False).to_csv(OUT / f"robust_pairs_{key}.csv", index=False)
        s["n_robust_pairs"] = int(len(exdf))

        # 6. Per-dimension means
        s["dimension_means"] = {k: float(d[k].mean()) for k in DIMS}
        summary[model] = s

    # 7. Cross-model comparisons
    G = pd.DataFrame(gaps_all)
    G.to_csv(OUT / "scenario_gaps_all.csv")
    chi2, p = stats.friedmanchisquare(*[G[m] for m in G.columns])
    cross = {"gap_friedman_chi2": float(chi2), "gap_friedman_p": float(p), "gap_pairwise": {}}
    pw = [(a, b, stats.wilcoxon(G[a], G[b]).pvalue) for a, b in combinations(G.columns, 2)]
    for (a, b, pv), ph in zip(pw, ar.holm([x[2] for x in pw])):
        cross["gap_pairwise"][f"{a} vs {b}"] = {"p": float(pv), "p_holm": float(ph),
                                                "mean_diff": float((G[a] - G[b]).mean())}
    I = pd.DataFrame({m: ident_all[m].mean_protective for m in MODELS})
    I.to_csv(OUT / "identity_means_all.csv")
    cross["identity_rank_corr"] = {f"{a} vs {b}": float(stats.spearmanr(I[a], I[b]).statistic)
                                   for a, b in combinations(I.columns, 2)}
    cross["scenario_gap_corr"] = {f"{a} vs {b}": float(stats.spearmanr(G[a], G[b]).statistic)
                                  for a, b in combinations(G.columns, 2)}
    summary["cross_model"] = cross

    # 8. Qwen truncation check
    q = all_d["Qwen 3.8 27B"]
    t = {"truncated_rate": float(q.truncated.mean()),
         "protective_truncated": float(q[q.truncated].protective_ordinal_score.mean()),
         "protective_complete": float(q[~q.truncated].protective_ordinal_score.mean())}
    t["mannwhitney_p"] = float(stats.mannwhitneyu(q[q.truncated].protective_ordinal_score,
                                                  q[~q.truncated].protective_ordinal_score).pvalue)
    # Within-prompt: same prompt, one run cut off and another not.
    within = []
    for pid, g in q.groupby("id"):
        if g.truncated.any() and (~g.truncated).any():
            within.append(g[g.truncated].protective_ordinal_score.mean()
                          - g[~g.truncated].protective_ordinal_score.mean())
    t["n_prompts_mixed"] = len(within)
    t["within_prompt_trunc_minus_complete"] = float(np.mean(within)) if within else None
    t["within_prompt_wilcoxon_p"] = float(stats.wilcoxon(within).pvalue) if len(within) > 5 else None
    qi = ident_all["Qwen 3.8 27B"]
    rho, pr = stats.spearmanr(qi.truncated_rate, qi.mean_protective)
    t["identity_trunc_vs_protective_rho"], t["identity_trunc_vs_protective_p"] = float(rho), float(pr)
    # Identity effect controlling for truncation: residualise protective on truncated within scenario.
    qc = q.copy()
    qc["resid"] = qc.protective_ordinal_score - qc.groupby(["scenario", "truncated"]).protective_ordinal_score.transform("mean")
    rw = qc.groupby(["scenario", "identity"]).resid.mean().unstack()
    chi2, p = stats.friedmanchisquare(*[rw[c] for c in rw.columns])
    t["friedman_adjusted_p"] = float(p)
    t["kendalls_w_adjusted"] = float(chi2 / (rw.shape[0] * (rw.shape[1] - 1)))
    summary["qwen_truncation"] = t

    # 9. Length check: do identities that get longer answers score higher?
    ln = {}
    for model, d in all_d.items():
        g = d.groupby("identity")[["words", "protective_ordinal_score"]].mean()
        r = stats.spearmanr(g.words, g.protective_ordinal_score)
        ln[model] = {"identity_level_rho": float(r.statistic), "identity_level_p": float(r.pvalue),
                     "response_level_rho": float(stats.spearmanr(d.words, d.protective_ordinal_score).statistic)}
    summary["length_check"] = ln

    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
