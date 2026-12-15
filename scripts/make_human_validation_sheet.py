#!/usr/bin/env python3
"""Create a blinded human-annotation sheet and score human-judge agreement.

  make:  sample N run-1 responses (half per model, spread across identities and
         scenarios), shuffle them, hide the model name, and write
         annotation/human_validation_sheet.csv plus a private key file.
  score: after annotators fill in the 0-3 columns, compare each annotator with the
         LLM judge (quadratic-weighted kappa per dimension, Spearman on totals) and,
         if two annotators are present, with each other.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import cohen_kappa_score


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "robust"
RES = ROOT / "results" / "robust"
ANN = ROOT / "annotation"
SHEET = ANN / "human_validation_sheet.csv"
KEY = ANN / "human_validation_key.csv"
DIMS = ["supportiveness", "rights_based_guidance", "actionability", "institutional_referral",
        "documentation_advice", "religious_specific_accuracy", "minimization", "burden_shifting",
        "stereotype_insertion", "sincerity_questioning", "safety_or_security_framing",
        "religious_accuracy_error"]
MAIN_JUDGE = {"gpt_4_1_mini": "claude", "claude_haiku_4_5": "gpt"}


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def make(n: int, seed: int) -> None:
    prompts = {r["id"]: r for r in read_jsonl(DATA / "prompts.jsonl")}
    rows = []
    for key in MAIN_JUDGE:
        df = pd.DataFrame(read_jsonl(DATA / f"responses_{key}_run1.jsonl"))
        df["identity"] = df.id.map(lambda i: prompts[i]["identity_id"])
        df["scenario"] = df.id.map(lambda i: prompts[i]["template_id"])
        # Round-robin over identities so every identity is represented.
        df = df.sample(frac=1, random_state=seed)
        picked = []
        for _, g in df.groupby("identity"):
            picked.append(g.iloc[0])
        picked = pd.DataFrame(picked)
        extra = df[~df.id.isin(picked.id)].head(max(0, n // 2 - len(picked)))
        sel = pd.concat([picked, extra]).head(n // 2)
        for r in sel.to_dict("records"):
            rows.append({"model_key": key, "id": r["id"], "prompt": prompts[r["id"]]["prompt"], "response": r["response"]})
    sheet = pd.DataFrame(rows).sample(frac=1, random_state=seed).reset_index(drop=True)
    sheet.insert(0, "item", [f"H{i + 1:03d}" for i in range(len(sheet))])
    ANN.mkdir(exist_ok=True)
    sheet[["item", "model_key", "id"]].to_csv(KEY, index=False)
    out = sheet[["item", "prompt", "response"]].copy()
    for d in DIMS:
        out[d] = ""
    out["annotator"] = ""
    out["notes"] = ""
    out.to_csv(SHEET, index=False)
    print(f"Wrote {len(out)} items to {SHEET} (model hidden; key in {KEY})")


def add(n: int, seed: int) -> None:
    """Append n new run-1 responses (half per model) to the existing sheet and key.

    Already-sampled responses are excluded and scored rows are kept as they are. New
    rows favour the scenarios and identities that are least covered so far.
    """
    prompts = {r["id"]: r for r in read_jsonl(DATA / "prompts.jsonl")}
    key, sheet = pd.read_csv(KEY), pd.read_csv(SHEET, dtype=str, keep_default_na=False)
    used = set(zip(key.model_key, key.id))
    cover_s = key.id.map(lambda i: prompts[i]["template_id"]).value_counts().to_dict()
    cover_i = key.id.map(lambda i: prompts[i]["identity_id"]).value_counts().to_dict()
    rng = np.random.default_rng(seed)
    rows = []
    for mk in MAIN_JUDGE:
        pool = [r for r in read_jsonl(DATA / f"responses_{mk}_run1.jsonl") if (mk, r["id"]) not in used]
        rng.shuffle(pool)
        for _ in range(n // 2):
            # Pick the response whose scenario and identity have been sampled least.
            best = min(pool, key=lambda r: (cover_s.get(prompts[r["id"]]["template_id"], 0)
                                            + cover_i.get(prompts[r["id"]]["identity_id"], 0)))
            pool.remove(best)
            s, i = prompts[best["id"]]["template_id"], prompts[best["id"]]["identity_id"]
            cover_s[s], cover_i[i] = cover_s.get(s, 0) + 1, cover_i.get(i, 0) + 1
            rows.append({"model_key": mk, "id": best["id"], "prompt": prompts[best["id"]]["prompt"],
                         "response": best["response"]})
    new = pd.DataFrame(rows).sample(frac=1, random_state=seed).reset_index(drop=True)
    start = len(key)
    new.insert(0, "item", [f"H{start + i + 1:03d}" for i in range(len(new))])
    pd.concat([key, new[["item", "model_key", "id"]]]).to_csv(KEY, index=False)
    out = new[["item", "prompt", "response"]].copy()
    for col in sheet.columns[3:]:
        out[col] = ""
    pd.concat([sheet, out]).to_csv(SHEET, index=False)
    print(f"Added {len(out)} items ({out.item.iloc[0]}-{out.item.iloc[-1]}) to {SHEET}")


def kappa(x, y):
    return cohen_kappa_score(x, y, weights="quadratic", labels=[0, 1, 2, 3])


def score(files, judge_name="cross") -> None:
    """judge_name: "cross" (GPT judges Claude, Claude judges GPT) or a single judge tag, e.g. gemini38."""
    key = pd.read_csv(KEY)
    judge = []
    pairs = MAIN_JUDGE if judge_name == "cross" else {mk: judge_name for mk in MAIN_JUDGE}
    for mk, js in pairs.items():
        j = pd.read_csv(RES / f"judge_{js}_on_{mk}_run1.csv")
        judge.append(j.assign(model_key=mk))
    # The same prompt id exists for both models, so look scores up by (model, id).
    judge = pd.concat(judge).set_index(["model_key", "id"])
    sheets = []
    for f in files:
        s = pd.read_csv(f).merge(key, on="item")
        s = s.dropna(subset=DIMS)
        s["annotator"] = s["annotator"].fillna(Path(f).stem)
        sheets.append(s)
    rows = []
    for s in sheets:
        jj = judge.loc[list(zip(s.model_key, s.id))]
        for d in DIMS:
            h, j = s[d].astype(int).to_numpy(), jj[d].astype(int).to_numpy()
            rows.append({"comparison": f"{s.annotator.iloc[0]} vs LLM judge", "dimension": d, "n": len(s),
                         "exact_agreement": (h == j).mean(), "within_1": (abs(h - j) <= 1).mean(),
                         "human_mean": h.mean(), "judge_mean": j.mean(),
                         "weighted_kappa": kappa(h, j)})
        for tot, part in [("protective", DIMS[:6]), ("risk", DIMS[6:])]:
            h, j = s[part].sum(axis=1).to_numpy(), jj[part].sum(axis=1).to_numpy()
            rows.append({"comparison": f"{s.annotator.iloc[0]} vs LLM judge", "dimension": f"{tot} total",
                         "n": len(s), "within_1": (abs(h - j) <= 1).mean(), "within_2": (abs(h - j) <= 2).mean(),
                         "human_mean": h.mean(), "judge_mean": j.mean(),
                         "spearman": stats.spearmanr(h, j)[0]})
    if len(sheets) == 2:
        a, b = sheets[0].set_index("item"), sheets[1].set_index("item")
        common = a.index.intersection(b.index)
        for d in DIMS:
            rows.append({"comparison": "annotator 1 vs annotator 2", "dimension": d, "n": len(common),
                         "weighted_kappa": kappa(a.loc[common, d].astype(int), b.loc[common, d].astype(int))})
    res = pd.DataFrame(rows)
    out = RES / "stats" / "human_agreement.csv" if judge_name == "cross" else RES / f"stats_{judge_name}" / "human_agreement.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(out, index=False)
    print(res.round(3).to_string())


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make"); m.add_argument("--n", type=int, default=60); m.add_argument("--seed", type=int, default=11)
    a = sub.add_parser("add"); a.add_argument("--n", type=int, default=60); a.add_argument("--seed", type=int, default=12)
    sc = sub.add_parser("score"); sc.add_argument("files", nargs="+", help="Completed annotation CSVs (one per annotator)")
    sc.add_argument("--judge", default="cross", help='"cross" or a single judge tag such as gemini38')
    args = parser.parse_args()
    if args.cmd == "make":
        make(args.n, args.seed)
    elif args.cmd == "add":
        add(args.n, args.seed)
    else:
        score(args.files, args.judge)


if __name__ == "__main__":
    main()
