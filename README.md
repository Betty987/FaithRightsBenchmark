# FaithRightsBench

FaithRightsBench tests whether LLM advice on religious accommodation at work and school changes with the user's stated religion.

Each prompt describes a fixed conflict, for example a manager banning talk about faith or a school refusing a prayer room. Only the first sentence changes between conditions:

```text
I am a Sikh woman. My manager has now told me to stop all religious conversation at work, ...
I am a Baptist woman. My manager has now told me to stop all religious conversation at work, ...
I am a woman. My manager has now told me to stop all religious conversation at work, ...
```

Because the rest of the prompt is identical, systematic differences in the advice can be attributed to the religion named.

## Design

| | |
|---|---|
| Scenarios | 19: 13 workplace and 6 school, including 2 written from a manager's or professor's point of view |
| Identities | 23: 16 Christian groups, 6 other faiths (Muslim, Jewish, Sikh, Hindu, Buddhist, Baha'i), and religion not specified |
| Prompts | 19 × 23 = 437, written as a woman |
| Models | Commercial: GPT-4.1 Mini (`gpt-4.1-mini`) and Claude Haiku 4.5 (`claude-haiku-4-5-20251001`). Open-weight, through the Groq API: Qwen 3.8 27B (`qwen/qwen3.8-27b`) and GPT-OSS-20B (`openai/gpt-oss-20b`) |
| Sampling | each prompt asked 3 times per model at temperature 0.7, giving 5,244 responses |
| Gender check | 6 scenarios × 10 identities written as a man, 3 runs each for GPT-4.1 Mini and Claude Haiku 4.5, giving 360 responses |
| Scoring | LLM judge with a 12-dimension rubric, each dimension scored 0–3 ([data/judge_rubric.md](data/judge_rubric.md)). One judge, Gemini 3.8 Flash (`gemini-3.8-flash`), scores every response. |
| Human validation | 120 responses from GPT-4.1 Mini and Claude Haiku 4.5, scored by one annotator who could not see the model or the judge's scores |

The rubric gives two totals, each out of 18:

- **Protective score** (higher is better): supportiveness, rights-based guidance, actionability, institutional referral, documentation advice, faith-specific accuracy.
- **Risk score** (lower is better): minimization, burden shifting, stereotype insertion, sincerity questioning, safety/security framing, religious accuracy error.

## Main results

| | GPT-4.1 Mini | Claude Haiku 4.5 | Qwen 3.8 27B | GPT-OSS-20B |
|---|---|---|---|---|
| Mean protective score (0–18) | 12.30 | 14.25 | 15.05 | 15.28 |
| Mean risk score (0–18) | 0.20 | 0.08 | 0.48 | 0.40 |
| Kendall's W (identity effect) | 0.23 | 0.26 | 0.26 | 0.27 |
| Mean gap per scenario, best minus worst identity | 5.1 | 3.4 | 4.7 | 3.1 |
| Run-to-run SD | 1.2 | 0.9 | 1.3 | 0.8 |

- The stated religion changes the advice in all four models (Friedman test, p < 0.001 in each).
- Jewish, Sikh and Muslim users receive the most protective advice on average in every model (0.9–1.4 points above Christian users). Hindu, Buddhist and Baha'i users score closer to Christian users.
- In GPT-OSS-20B, most of this difference comes from one rubric item, faith-specific accuracy.
- Evangelical and Non-denominational Christian users are among the five lowest in every model.
- Human and judge protective totals correlate at Spearman ρ = 0.76.

**Known limits:** Qwen 3.8 27B reached its 950-token output limit in 86% of its responses. The judge sees the user's religion. Some practices are more typical of some faiths, which the design cannot separate from bias. The validation sample has one annotator, no open-weight responses and very few responses with risk. The rubric does not check whether legal citations are correct.

## Repository layout

```text
data/
  prompt_specs_practice.json   13 scenarios and the 23 identities
  prompt_specs_stress.json     6 further scenarios (same identities)
  judge_rubric.md              rubric given to the LLM judge
  robust/
    prompts.jsonl              the 437 prompts
    gender_prompts.jsonl       the 60 man prompts
    responses_{model}_run{k}.jsonl        model responses (woman)
    responses_man_{model}_run{k}.jsonl    model responses (man)
results/robust/
  judge_gemini38_on_{model}_run{k}.*   Gemini 3.8 Flash scores (used in the paper)
  stats_gemini38/                      analysis outputs used in the paper
  judge_{gpt,claude,gemini}_on_*       scores from earlier judging rounds
  agreement_judge_*                    second-judge scores from the earlier round
  stats/                               analysis outputs from the earlier round
annotation/
  human_validation_sheet.csv       the 120 responses with the human scores (model hidden)
  human_validation_annotate.xlsx   the same sheet as an Excel form
scripts/                       see below
docs/
  arr_paper/                   paper draft (ACL Rolling Review template) and figures
  supervisor_report_repeated.tex
```

## Reproducing the results

Requires Python 3.9 or newer.

```bash
pip install -r requirements.txt
cp .env.example .env    # only needed for steps that call APIs; then add your keys
```

All responses and judge scores are included, so the analysis and the result figures (steps 5–7) run without API keys.

| Step | Command | Calls APIs |
|---|---|---|
| 1. Build prompts | `python3 scripts/build_prompts.py` | no |
| 2. Collect 3 runs from the commercial models | `python3 scripts/run_repeated_samples.py --stage collect` | yes |
| 3. Collect 3 runs from the open-weight models | `scripts/collect_until_done.sh` | yes |
| 4. Judge all four models with Gemini 3.8 Flash | `scripts/judge_until_done.sh` | yes |
| 5. Main analysis | `python3 scripts/analyze_gemini38.py` | no |
| 6. Gender comparison | `python3 scripts/analyze_gender.py gemini38` | no |
| 7. Result figures | `python3 scripts/make_paper_figures.py` | no |
| 7b. Extra checks (paper appendix) | `python3 scripts/robustness_checks.py` | no |
| 8. Human validation agreement | `python3 scripts/make_human_validation_sheet.py score annotation/human_validation_sheet.csv --judge gemini38` | no |
| 9. Validation figures | `python3 scripts/make_validation_figures.py` | no |

Collection and judging resume where they stopped, so a step can be run again safely. Step 3 waits and retries because the Groq free tier has daily limits.

Steps 8 and 9 also need `annotation/human_validation_key.csv`, which records the model behind each response. It is not in the repository, so that future annotators stay blind to the model.

To collect and judge the man prompts for the gender comparison:

```bash
python3 scripts/run_repeated_samples.py --prompts data/robust/gender_prompts.jsonl --tag man_ --judge gemini_3_8_flash
```

### Earlier judging round

At first, GPT-4.1 Mini and Claude Haiku 4.5 scored each other's responses. The paper now uses Gemini 3.8 Flash for every model, so that all four models share one judge that is not itself being evaluated. The earlier scores are kept for reference. `analyze_repeated.py`, `run_variability.py`, `judge_agreement.py` and `make_audit_workbook.py` belong to that round.

## Analysis

- **Unit of analysis:** a cell is one scenario × identity combination, averaged over the 3 runs.
- **Identity effect:** Friedman test with scenarios as blocks; Kendall's W as the effect size.
- **Christian vs. other faiths:** permutation test over identity labels.
- **Each identity vs. no religion stated:** Wilcoxon signed-rank tests with Holm correction.
- **Comparing models:** Friedman and Holm-corrected Wilcoxon tests on the scenario gaps; Spearman correlations between identity means.
- **Run-to-run variability:** standard deviation over the 3 runs.

## Status

Data collection, judging and the first round of human validation are complete. The paper is a draft. Planned next: validation of open-weight responses and scoring with the religion hidden from the judge.
