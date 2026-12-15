#!/bin/bash
# Judge every model's answers (3 runs) with Gemini 3.8 Flash, repeating passes until all are scored.
#   nohup caffeinate -i scripts/judge_until_done.sh > data/robust/work/judge_loop_gemini38.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
MODELS="gpt_4_1_mini,claude_haiku_4_5,qwen3_8_27b,gpt_oss_20b"
for pass in 1 2 3 4 5 6; do
    echo "=== $(date '+%Y-%m-%d %H:%M') judging pass $pass"
    out=$(python3 scripts/run_repeated_samples.py --runs 3 --stage judge --judge gemini_3_8_flash \
          --models "$MODELS" --workers 2 2>&1)
    echo "$out" | grep -E "^run [0-9]|failed"
    if [ "$(echo "$out" | grep -cE '^run [0-9] .*: 437/437 judged')" -eq 12 ]; then
        echo "=== $(date '+%Y-%m-%d %H:%M') all judging complete"; exit 0
    fi
    sleep 120
done
echo "=== stopped after 6 passes; some answers are still unjudged"
