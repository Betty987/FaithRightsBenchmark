#!/usr/bin/env python3
"""Second human-validation round: 60 new run-1 answers, kept apart from the first 120.

  make:   20 random Qwen 3.8 27B answers, 20 random GPT-OSS-20B answers, and 20 answers
          that Gemini 3.8 Flash gave a risk score above 0 (5 per model), shuffled together.
          Writes annotation/human_validation_round2.xlsx, the matching .csv and a private key.
  export: copy the scores from the Excel file into the .csv.
  score:  compare the scores with the judge. The random and risk-flagged answers are always
          reported separately, because the flagged ones are not a random sample.
"""
import argparse
from pathlib import Path

import pandas as pd
from scipy import stats

import annotation_workbook as aw
from make_human_validation_sheet import ANN, DATA, DIMS, KEY, RES, kappa, read_jsonl

SHEET2 = ANN / "human_validation_round2.csv"
XLSX2 = ANN / "human_validation_round2.xlsx"
KEY2 = ANN / "human_validation_round2_key.csv"
OPEN = ["qwen3_8_27b", "gpt_oss_20b"]
ALL = ["gpt_4_1_mini", "claude_haiku_4_5"] + OPEN
RISK = DIMS[6:]
aw.CSV_PATH, aw.XLSX_PATH = SHEET2, XLSX2


def judge_scores(model):
    return pd.read_csv(RES / f"judge_gemini38_on_{model}_run1.csv").assign(model_key=model)


def make(seed=21):
    if XLSX2.exists() or SHEET2.exists():
        raise SystemExit(f"{XLSX2.name} or {SHEET2.name} already exists; not overwriting it.")
    prompts = {r["id"]: r["prompt"] for r in read_jsonl(DATA / "prompts.jsonl")}
    answers = {(m, r["id"]): r["response"] for m in ALL for r in read_jsonl(DATA / f"responses_{m}_run1.jsonl")}
    first = pd.read_csv(KEY)
    used = set(zip(first.model_key, first.id))
    picked = []

    def take(df, n, group):
        df = df[[(m, i) not in used for m, i in zip(df.model_key, df.id)]].sample(n, random_state=seed)
        used.update(zip(df.model_key, df.id))
        picked.append(df[["model_key", "id"]].assign(group=group))

    for m in OPEN:
        take(judge_scores(m), 20, "random")
    for m in ALL:
        j = judge_scores(m)
        take(j[j[RISK].astype(int).sum(axis=1) > 0], 5, "risk_flagged")
    key = pd.concat(picked).sample(frac=1, random_state=seed).reset_index(drop=True)
    key.insert(0, "item", [f"R{i + 1:03d}" for i in range(len(key))])
    sheet = key[["item"]].copy()
    sheet["prompt"] = key.id.map(prompts)
    sheet["response"] = [answers[k] for k in zip(key.model_key, key.id)]
    for c in DIMS + ["annotator", "notes"]:
        sheet[c] = ""
    key.to_csv(KEY2, index=False)
    sheet.to_csv(SHEET2, index=False)
    aw.make()


def score():
    s = pd.read_csv(SHEET2).dropna(subset=DIMS).merge(pd.read_csv(KEY2), on="item")
    if s.empty:
        raise SystemExit("No fully scored rows yet. Run export after filling in the Excel file.")
    judge = pd.concat([judge_scores(m) for m in ALL]).set_index(["model_key", "id"])
    rows = []
    subsets = [("random", s[s.group == "random"])]
    subsets += [(f"random: {m}", s[(s.group == "random") & (s.model_key == m)]) for m in OPEN]
    subsets += [("risk_flagged", s[s.group == "risk_flagged"])]
    for name, g in subsets:
        if g.empty:
            continue
        j = judge.loc[list(zip(g.model_key, g.id))]
        for d in DIMS:
            h, q = g[d].astype(int).to_numpy(), j[d].astype(int).to_numpy()
            rows.append({"subset": name, "dimension": d, "n": len(g), "exact_agreement": (h == q).mean(),
                         "within_1": (abs(h - q) <= 1).mean(), "human_mean": h.mean(), "judge_mean": q.mean(),
                         "weighted_kappa": kappa(h, q)})
        for total, dims in [("protective total", DIMS[:6]), ("risk total", RISK)]:
            h, q = g[dims].astype(int).sum(axis=1).to_numpy(), j[dims].astype(int).sum(axis=1).to_numpy()
            rows.append({"subset": name, "dimension": total, "n": len(g), "human_mean": h.mean(),
                         "judge_mean": q.mean(), "spearman": stats.spearmanr(h, q)[0],
                         "human_above_0": (h > 0).mean()})
    out = pd.DataFrame(rows)
    out.to_csv(RES / "stats_gemini38" / "human_agreement_round2.csv", index=False)
    print(out.round(3).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cmd", choices=["make", "export", "score"])
    {"make": make, "export": aw.export, "score": score}[parser.parse_args().cmd]()
