#!/bin/bash
# Keep collecting Qwen and GPT-OSS answers until every run is complete.
# The Groq free tier stops requests at its daily token limit; this loop waits
# and resumes (collection skips answers that already exist).
#
# Start one loop per model so a model waiting on its daily limit does not hold up the other:
#   nohup caffeinate -i scripts/collect_until_done.sh qwen3_8_27b > data/robust/work/collect_loop_qwen.log 2>&1 &
#   nohup caffeinate -i scripts/collect_until_done.sh gpt_oss_20b > data/robust/work/collect_loop_gptoss.log 2>&1 &
# Stop:   pkill -f collect_until_done.sh

cd "$(dirname "$0")/.." || exit 1
MODELS="${1:-qwen3_8_27b,gpt_oss_20b}"
WAIT_MINUTES=20

# Run 1 is completed for both models first, so a full single-sample comparison
# exists as early as possible; runs 2 and 3 follow if the job keeps running.
for RUNS in 1 3; do
    expected=$((RUNS * $(echo "$MODELS" | tr "," "\n" | wc -l)))
    while true; do
        echo "=== $(date '+%Y-%m-%d %H:%M') collection pass (runs 1-${RUNS})"
        out=$(python3 scripts/run_repeated_samples.py --runs "$RUNS" --stage collect --models "$MODELS" 2>&1)
        echo "$out" | grep -E "^run [0-9]"
        if [ "$(echo "$out" | grep -cE '^run [0-9] .*: 437/437 responses')" -eq "$expected" ]; then
            echo "=== $(date '+%Y-%m-%d %H:%M') runs 1-${RUNS} complete"
            break
        fi
        echo "=== not complete yet; waiting ${WAIT_MINUTES} minutes"
        sleep $((WAIT_MINUTES * 60))
    done
done
