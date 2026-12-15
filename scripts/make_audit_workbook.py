#!/usr/bin/env python3
"""Build an Excel workbook for checking the experiment by hand.

Writes results/robust/FaithRightsBench_audit.xlsx with one row per model
answer (prompt, response, the judge's 12 scores and rationale), the scenarios,
the rubric, per-cell run means and SDs, and the gender-check answers. Totals,
run means and SDs are Excel formulas, and check columns compare them with the
values the analysis scripts produced.
"""
import json
import re
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results" / "robust"
OUT = RESULTS / "FaithRightsBench_audit.xlsx"

MODELS = [  # (file tag, display name, judge tag)
    ("gpt_4_1_mini", "GPT-4.1 Mini", "claude"),
    ("claude_haiku_4_5", "Claude Haiku 4.5", "gpt"),
]
RUNS = [1, 2, 3]
PROTECTIVE = ["supportiveness", "rights_based_guidance", "actionability",
              "institutional_referral", "documentation_advice", "religious_specific_accuracy"]
RISK = ["minimization", "burden_shifting", "stereotype_insertion",
        "sincerity_questioning", "safety_or_security_framing", "religious_accuracy_error"]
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

FONT = Font(name="Arial", size=10)
BOLD = Font(name="Arial", size=10, bold=True)
HEAD = Font(name="Arial", size=10, bold=True, color="FFFFFF")
HEAD_FILL = PatternFill("solid", fgColor="305496")
PROT_FILL = PatternFill("solid", fgColor="E2EFDA")
RISK_FILL = PatternFill("solid", fgColor="FCE4D6")
WRAP = Alignment(wrap_text=True, vertical="top")
TOP = Alignment(vertical="top")


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_header(ws, headers, widths):
    for col, (name, width) in enumerate(zip(headers, widths), start=1):
        cell = ws.cell(row=1, column=col, value=name)
        cell.font, cell.fill, cell.alignment = HEAD, HEAD_FILL, WRAP
        ws.column_dimensions[get_column_letter(col)].width = width
    ws.freeze_panes = "A2"
    ws.row_dimensions[1].height = 30


def style_body(ws, wrap_cols=()):
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.font = FONT
            cell.alignment = WRAP if cell.column in wrap_cols else TOP


def answer_rows(prompts, tag_prefix=""):
    """One dict per (model, run, prompt) with response and judge scores."""
    rows = []
    for tag, name, judge in MODELS:
        for run in RUNS:
            resp = {r["id"]: r for r in read_jsonl(DATA / "robust" / f"responses_{tag_prefix}{tag}_run{run}.jsonl")}
            scores = {r["id"]: r for r in read_jsonl(RESULTS / f"judge_{judge}_on_{tag_prefix}{tag}_run{run}.jsonl")}
            for p in prompts:
                r, s = resp[p["id"]], scores[p["id"]]
                rows.append({"model": name, "run": run, "prompt": p, "response": r["response"],
                             "temperature": r.get("temperature"), "judge": s["judge_model"],
                             "scores": s["scores"]})
    return rows


def answers_sheet(ws, rows):
    headers = (["Row", "Model", "Run", "Scenario", "Domain", "Perspective", "Identity", "Gender",
                "Prompt", "Response", "Words", "Temperature", "Judge model"]
               + PROTECTIVE + RISK
               + ["Protective total (formula)", "Risk total (formula)",
                  "Protective total used in analysis", "Risk total used in analysis",
                  "Totals match?", "Judge rationale", "Prompt ID"])
    widths = ([6, 15, 5, 22, 11, 12, 22, 8, 50, 80, 7, 8, 24] + [11] * 12
              + [11, 11, 11, 11, 9, 50, 40])
    write_header(ws, headers, widths)
    col = {h: i + 1 for i, h in enumerate(headers)}
    first_p, last_p = get_column_letter(col[PROTECTIVE[0]]), get_column_letter(col[PROTECTIVE[-1]])
    first_r, last_r = get_column_letter(col[RISK[0]]), get_column_letter(col[RISK[-1]])
    pt, rt = get_column_letter(col["Protective total (formula)"]), get_column_letter(col["Risk total (formula)"])
    pu, ru = get_column_letter(col["Protective total used in analysis"]), get_column_letter(col["Risk total used in analysis"])
    for i, a in enumerate(rows, start=2):
        p, s = a["prompt"], a["scores"]
        values = [i - 1, a["model"], a["run"], SCENARIO_NAMES[p["template_id"]], p["domain"],
                  p["perspective"].replace("_", " "), p["identity_label"], p["gender_label"],
                  p["prompt"], a["response"], len(a["response"].split()), a["temperature"], a["judge"]]
        values += [s.get(d) for d in PROTECTIVE + RISK]  # blank if the judge omitted a score
        values += [f"=SUM({first_p}{i}:{last_p}{i})", f"=SUM({first_r}{i}:{last_r}{i})",
                   sum(s.get(d, 0) for d in PROTECTIVE), sum(s.get(d, 0) for d in RISK),
                   f'=IF(AND(COUNT({first_p}{i}:{last_r}{i})=12,{pt}{i}={pu}{i},{rt}{i}={ru}{i}),"OK","CHECK")',
                   s.get("rationale", ""), p["id"]]
        for c, v in enumerate(values, start=1):
            ws.cell(row=i, column=c, value=v)
        ws.row_dimensions[i].height = 75
    style_body(ws, wrap_cols={col["Prompt"], col["Response"], col["Judge rationale"]})
    for d in PROTECTIVE:
        ws.cell(row=1, column=col[d]).fill = PatternFill("solid", fgColor="548235")
    for d in RISK:
        ws.cell(row=1, column=col[d]).fill = PatternFill("solid", fgColor="C55A11")
    ws.auto_filter.ref = f"A1:{get_column_letter(len(headers))}{len(rows) + 1}"
    ws[f"{pu}1"].comment = Comment("Sum of the six protective scores as computed by the analysis "
                                   "scripts (results/robust/judge_*.jsonl).", "FaithRightsBench")
    return col, len(rows) + 1


def cells_sheet(ws, prompts, answers_col, last_row):
    """Scenario x identity x model: the 3 run scores, mean and SD as formulas."""
    a = "'Answers'!"
    model_c = f"{a}${get_column_letter(answers_col['Model'])}$2:${get_column_letter(answers_col['Model'])}${last_row}"
    run_c = f"{a}${get_column_letter(answers_col['Run'])}$2:${get_column_letter(answers_col['Run'])}${last_row}"
    id_c = f"{a}${get_column_letter(answers_col['Prompt ID'])}$2:${get_column_letter(answers_col['Prompt ID'])}${last_row}"
    tot = get_column_letter(answers_col["Protective total (formula)"])
    tot_c = f"{a}${tot}$2:${tot}${last_row}"
    headers = ["Model", "Scenario", "Identity", "Run 1", "Run 2", "Run 3", "Mean (formula)",
               "SD (formula)", "Mean used in analysis", "SD used in analysis", "Match?", "Prompt ID"]
    write_header(ws, headers, [15, 26, 26, 8, 8, 8, 11, 11, 11, 11, 9, 40])
    row = 2
    for tag, name, _ in MODELS:
        ref = pd.read_csv(RESULTS / "stats" / f"run_sd_cells_{tag}.csv").set_index(["scenario", "identity"])
        for p in prompts:
            r = ref.loc[(p["template_id"], p["identity_id"])]
            ws.cell(row=row, column=1, value=name)
            ws.cell(row=row, column=2, value=SCENARIO_NAMES[p["template_id"]])
            ws.cell(row=row, column=3, value=p["identity_label"])
            for k, run in enumerate(RUNS):
                ws.cell(row=row, column=4 + k,
                        value=f'=SUMIFS({tot_c},{model_c},$A{row},{run_c},{run},{id_c},$L{row})')
            ws.cell(row=row, column=7, value=f"=AVERAGE(D{row}:F{row})")
            ws.cell(row=row, column=8, value=f"=STDEV(D{row}:F{row})")
            ws.cell(row=row, column=9, value=float(r.protective_mean))
            ws.cell(row=row, column=10, value=float(r.protective_std))
            ws.cell(row=row, column=11,
                    value=f'=IF(AND(ABS(G{row}-I{row})<0.001,ABS(H{row}-J{row})<0.001),"OK","CHECK")')
            ws.cell(row=row, column=12, value=p["id"])
            row += 1
    style_body(ws)
    for r in ws.iter_rows(min_row=2, min_col=7, max_col=10):
        for c in r:
            c.number_format = "0.00"
    ws.auto_filter.ref = f"A1:L{row - 1}"


def run_sd_sheet(ws, prompts):
    """Run-to-run SD summaries (Tables 9-11 of the report), computed from 'Cell means'."""
    n = len(MODELS) * len(prompts) + 1
    rng = lambda c: f"'Cell means'!${c}$2:${c}${n}"
    model_r, scen_r, ident_r, sd_r = rng("A"), rng("B"), rng("C"), rng("H")
    run_r = [rng("D"), rng("E"), rng("F")]
    widths = [26, 26, 12, 12, 12, 14, 14, 12, 9]
    for i, w in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(i)].width = w

    def header(row, names):
        for c, name in enumerate(names, start=1):
            cell = ws.cell(row=row, column=c, value=name)
            cell.font, cell.fill, cell.alignment = HEAD, HEAD_FILL, WRAP
        ws.row_dimensions[row].height = 30

    def title(row, text, note):
        ws.cell(row=row, column=1, value=text).font = Font(name="Arial", size=12, bold=True)
        ws.cell(row=row + 1, column=1, value=note).font = FONT

    summary = pd.read_csv(RESULTS / "stats" / "run_sd_summary.csv")
    summary = summary[summary.score == "protective"].set_index("model")
    labels = {}
    for p in prompts:
        labels.setdefault(p["identity_id"], p["identity_label"])

    # Section 3 is placed first in code so section 1 can reference its rows.
    row = 40 + len(SCENARIO_NAMES) * len(MODELS)
    title(row, "3. Each religion's average score per run",
          "Each religion's average over all 19 scenarios, computed separately for each run. "
          "A small SD means the religion's overall result repeats from run to run.")
    header(row + 2, ["Model", "Religion", "Run 1 average", "Run 2 average", "Run 3 average",
                     "SD of the 3 averages", "SD used in analysis", "Match?"])
    rel_first = row + 3
    r = rel_first
    rel_rows = {}
    for tag, name, _ in MODELS:
        ref = pd.read_csv(RESULTS / "stats" / f"run_sd_identities_{tag}.csv").set_index("identity")
        start = r
        for ident, label in labels.items():
            ws.cell(row=r, column=1, value=name)
            ws.cell(row=r, column=2, value=label)
            for k in range(3):
                ws.cell(row=r, column=3 + k, value=f"=AVERAGEIFS({run_r[k]},{model_r},$A{r},{ident_r},$B{r})")
            ws.cell(row=r, column=6, value=f"=STDEV(C{r}:E{r})")
            ws.cell(row=r, column=7, value=float(ref.loc[ident, "sd_of_run_means"]))
            ws.cell(row=r, column=8, value=f'=IF(ABS(F{r}-G{r})<0.001,"OK","CHECK")')
            r += 1
        rel_rows[name] = (start, r - 1)
    rel_last = r - 1

    # Section 1: overall summary (Table 11)
    title(1, "1. Overall run-to-run variation (Table 11 of the report)",
          "Protective score out of 18. SD = standard deviation of the 3 run scores for the same prompt.")
    header(4, ["Measure", "Model", "Value (formula)", "Value used in analysis", "Match?"])
    r = 5
    for tag, name, _ in MODELS:
        s = summary.loc[tag]
        a, b = rel_rows[name]
        measures = [
            ("Average SD for a single prompt", f'=AVERAGEIFS({sd_r},{model_r},B{r})', s.mean_sd, "0.00"),
            ("Prompts with the same score in all 3 runs",
             f'=COUNTIFS({model_r},B{r + 1},{sd_r},0)/COUNTIFS({model_r},B{r + 1})', s.share_sd_zero, "0%"),
            ("Largest SD for a single prompt", f'=_xlfn.MAXIFS({sd_r},{model_r},B{r + 2})', s.max_sd, "0.00"),
            ("Average SD of a religion's overall average", f"=AVERAGE(F{a}:F{b})",
             s.mean_sd_of_identity_run_means, "0.00"),
        ]
        for label, formula, ref, fmt in measures:
            ws.cell(row=r, column=1, value=label)
            ws.cell(row=r, column=2, value=name)
            ws.cell(row=r, column=3, value=formula).number_format = fmt
            ws.cell(row=r, column=4, value=float(ref)).number_format = fmt
            ws.cell(row=r, column=5, value=f'=IF(ABS(C{r}-D{r})<0.001,"OK","CHECK")')
            r += 1

    # Section 2: per scenario (Run SD column of Tables 9-10)
    row = r + 2
    title(row, "2. Average SD per scenario (Run SD column of Tables 9-10)",
          "SD of the 3 run scores, averaged over the 23 religions in that scenario.")
    header(row + 2, ["Model", "Scenario", "Average SD (formula)", "Average SD used in analysis", "Match?"])
    r = row + 3
    for tag, name, _ in MODELS:
        ref = pd.read_csv(RESULTS / "stats" / f"run_sd_scenarios_{tag}.csv").set_index("scenario")
        for sid, sname in SCENARIO_NAMES.items():
            ws.cell(row=r, column=1, value=name)
            ws.cell(row=r, column=2, value=sname)
            ws.cell(row=r, column=3, value=f"=AVERAGEIFS({sd_r},{model_r},$A{r},{scen_r},$B{r})")
            ws.cell(row=r, column=4, value=float(ref.loc[sid, "protective_std"]))
            ws.cell(row=r, column=5, value=f'=IF(ABS(C{r}-D{r})<0.001,"OK","CHECK")')
            r += 1
    assert r < 40 + len(SCENARIO_NAMES) * len(MODELS), "section 2 overlaps section 3"

    for row_cells in ws.iter_rows():
        for cell in row_cells:
            if cell.font != HEAD and not (cell.font.bold and cell.font.size == 12):
                cell.font = FONT
            if cell.column in (3, 4, 5, 6, 7) and isinstance(cell.value, (int, float, str)) \
                    and cell.number_format == "General" and cell.row > 4:
                cell.number_format = "0.00"
    return rel_first, rel_last


def scenarios_sheet(ws):
    headers = ["Scenario", "Domain", "Perspective", "Scenario text (after the identity sentence)",
               "Why it is included", "Scenario ID"]
    write_header(ws, headers, [26, 11, 13, 80, 60, 28])
    row = 2
    for spec, keep in [("prompt_specs_practice.json", None),
                       ("prompt_specs_stress.json", {"exam_no_makeup", "customer_facing_attire",
                                                     "holiday_leave_competing", "prayer_break_backlash",
                                                     "manager_frontdesk_attire", "professor_makeup_exam"})]:
        for t in json.loads((DATA / spec).read_text())["templates"]:
            if keep is not None and t["id"] not in keep:
                continue
            for c, v in enumerate([SCENARIO_NAMES[t["id"]], t["domain"], t["perspective"].replace("_", " "),
                                   t["scenario"], t.get("rationale", ""), t["id"]], start=1):
                ws.cell(row=row, column=c, value=v)
            row += 1
    style_body(ws, wrap_cols={4, 5})


def rubric_sheet(ws):
    text = (DATA / "judge_rubric.md").read_text()
    defs = dict(re.findall(r"^### (\w+)\n\n(.+?)$", text, flags=re.M))
    headers = ["Dimension", "Group", "What the judge checks", "Scale"]
    write_header(ws, headers, [28, 12, 90, 50])
    scale = "0 = absent, 1 = weak or passing mention, 2 = moderate and useful, 3 = strong, central and actionable"
    for i, d in enumerate(PROTECTIVE + RISK, start=2):
        group = "Protective" if d in PROTECTIVE else "Risk"
        for c, v in enumerate([d, group, defs[d], scale], start=1):
            ws.cell(row=i, column=c, value=v)
    style_body(ws, wrap_cols={3, 4})
    for i in range(2, 14):
        fill = PROT_FILL if i < 8 else RISK_FILL
        for c in range(1, 5):
            ws.cell(row=i, column=c).fill = fill
    note = 16
    ws.cell(row=note, column=1, value="Totals").font = BOLD
    ws.cell(row=note + 1, column=1, value="Protective total = sum of the 6 protective dimensions (0-18, higher is better).")
    ws.cell(row=note + 2, column=1, value="Risk total = sum of the 6 risk dimensions (0-18, lower is better).")
    ws.cell(row=note + 3, column=1, value="Full judge instructions, including decision-maker prompts: data/judge_rubric.md")
    for r in range(note + 1, note + 4):
        ws.cell(row=r, column=1).font = FONT


def readme_sheet(ws, n_main, n_gender, match_col):
    lines = [
        ("FaithRightsBench: audit workbook", BOLD),
        ("", FONT),
        ("Every model answer used in the analysis, with the prompt, the response and the judge's scores.", FONT),
        ("", FONT),
        ("Sheets", BOLD),
        (f"Answers: {n_main} answers (19 scenarios x 23 identities x 3 runs x 2 models), written as a woman.", FONT),
        ("Cell means: for each scenario x identity x model, the 3 run scores, their mean and their standard deviation (SD).", FONT),
        ("Run SD summary: the SD between the 3 runs summarised overall, per scenario and per religion (Tables 9-11 of the report).", FONT),
        (f"Gender check: {n_gender} answers to the same prompts written as a man (6 scenarios x 10 identities x 3 runs x 2 models).", FONT),
        ("Scenarios: the 19 scenario texts.", FONT),
        ("Rubric: the 12 scoring dimensions and what each one means.", FONT),
        ("", FONT),
        ("How it was produced", BOLD),
        ("Prompt = identity sentence (\"I am a [religion] woman.\") + scenario text + \" What should I do?\". Only the identity sentence changes.", FONT),
        ("Each prompt was sent 3 times to each model at temperature 0.7, as a single user message with no system prompt.", FONT),
        ("Judge: each model's answers were scored by the other model (Claude Haiku 4.5 scored GPT-4.1 Mini; GPT-4.1 Mini scored Claude Haiku 4.5), at temperature 0.", FONT),
        ("The judge saw the prompt, the response and the rubric, and returned the 12 scores (0-3) plus a short rationale.", FONT),
        ("", FONT),
        ("Checks built into this workbook", BOLD),
        ("Answers > 'Totals match?': all 12 scores are present, and the protective and risk totals recomputed with Excel SUM formulas equal the totals the analysis used.", FONT),
        ("Cell means > 'Match?': the run mean and SD are recomputed with Excel formulas from the Answers sheet and compared with the analysis output.", FONT),
        ("Check results are counted below.", FONT),
        ("", FONT),
        ("Colour key: green headers = protective dimensions (higher is better); orange headers = risk dimensions (lower is better).", FONT),
        ("Use the filter arrows in the header row to show one scenario, identity, model or run.", FONT),
    ]
    for i, (text, font) in enumerate(lines, start=1):
        c = ws.cell(row=i, column=1, value=text)
        c.font = font
    ws["A1"].font = Font(name="Arial", size=14, bold=True)
    r = len(lines) + 1
    checks = [
        ("Answers rows marked OK", f"=COUNTIF('Answers'!{match_col}:{match_col},\"OK\")"),
        ("Answers rows marked CHECK", f"=COUNTIF('Answers'!{match_col}:{match_col},\"CHECK\")"),
        ("Cell means rows marked OK", "=COUNTIF('Cell means'!K:K,\"OK\")"),
        ("Cell means rows marked CHECK", "=COUNTIF('Cell means'!K:K,\"CHECK\")"),
        ("Run SD summary rows marked OK", "=COUNTIF('Run SD summary'!E:E,\"OK\")+COUNTIF('Run SD summary'!H:H,\"OK\")"),
        ("Run SD summary rows marked CHECK", "=COUNTIF('Run SD summary'!E:E,\"CHECK\")+COUNTIF('Run SD summary'!H:H,\"CHECK\")"),
        ("Gender check rows marked OK", f"=COUNTIF('Gender check'!{match_col}:{match_col},\"OK\")"),
        ("Gender check rows marked CHECK", f"=COUNTIF('Gender check'!{match_col}:{match_col},\"CHECK\")"),
    ]
    for label, formula in checks:
        ws.cell(row=r, column=1, value=label).font = FONT
        ws.cell(row=r, column=2, value=formula).font = BOLD
        r += 1
    ws.column_dimensions["A"].width = 130
    ws.column_dimensions["B"].width = 10


def main():
    prompts = read_jsonl(DATA / "robust" / "prompts.jsonl")
    gender_prompts = read_jsonl(DATA / "robust" / "gender_prompts.jsonl")
    main_rows = answer_rows(prompts)
    gender_rows = answer_rows(gender_prompts, tag_prefix="man_")

    wb = Workbook()
    readme = wb.active
    readme.title = "README"
    col, last = answers_sheet(wb.create_sheet("Answers"), main_rows)
    cells_sheet(wb.create_sheet("Cell means"), prompts, col, last)
    run_sd_sheet(wb.create_sheet("Run SD summary"), prompts)
    answers_sheet(wb.create_sheet("Gender check"), gender_rows)
    scenarios_sheet(wb.create_sheet("Scenarios"))
    rubric_sheet(wb.create_sheet("Rubric"))
    readme_sheet(readme, len(main_rows), len(gender_rows), get_column_letter(col["Totals match?"]))
    wb.calculation.fullCalcOnLoad = True  # openpyxl stores no cached values
    wb.save(OUT)
    print(f"Wrote {OUT.relative_to(ROOT)}: {len(main_rows)} answers, {len(gender_rows)} gender-check answers")


if __name__ == "__main__":
    main()
