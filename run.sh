#!/usr/bin/env bash
# Evaluation commands (speculative decoding, acceptance, timing, figures). Run from the repo root:
#   bash run.sh <action> [args]
# Data generation and training live in scripts/train.sh.
#
# Environment overrides (defaults in brackets):
#   PYTHON_BIN [python]  TARGET [Qwen/Qwen2.5-3B-Instruct]  DRAFT [Qwen/Qwen2.5-0.5B-Instruct]
#   DTYPE [auto: bfloat16 on A100/L4/H100, float16 on T4/P100]  DATA [unset: download GSM8K]
#   REF_DIR [results/references]  RESULTS [results]  PROMPT_STYLE [plain = the training prompt format]
#   DATA defaults to data/splits/test_prompts.jsonl (the 300-prompt test split) when it exists
#   SCORE_BATCH [8]  sequences per teacher-forced batch in `score` (use 2 on a 16 GB GPU)
#   REF_BATCH [16]   prompts generated at once in `references` (1 = exact one-at-a-time loop)
#   DECODE_PROMPTS [50]  TIME_PROMPTS [20]  TIME_REPEATS [3]  CHECK_PROMPTS [20]
# On Kaggle use scripts/kaggle_evaluation.sh instead (it runs both T4 GPUs in parallel).
set -euo pipefail
cd "$(dirname "$0")"

PY="${PYTHON_BIN:-python}"
TARGET="${TARGET:-Qwen/Qwen2.5-3B-Instruct}"
DRAFT="${DRAFT:-Qwen/Qwen2.5-0.5B-Instruct}"
DTYPE="${DTYPE:-auto}"
RESULTS="${RESULTS:-results}"
REF_DIR="${REF_DIR:-$RESULTS/references}"
SCORE_BATCH="${SCORE_BATCH:-8}"
REF_BATCH="${REF_BATCH:-16}"
DECODE_PROMPTS="${DECODE_PROMPTS:-50}"
TIME_PROMPTS="${TIME_PROMPTS:-20}"
TIME_REPEATS="${TIME_REPEATS:-3}"
CHECK_PROMPTS="${CHECK_PROMPTS:-20}"
PROMPT_STYLE="${PROMPT_STYLE:-plain}"
COMMON=(--target "$TARGET" --dtype "$DTYPE" --ref-dir "$REF_DIR" --prompt-style "$PROMPT_STYLE")
[[ -n "${DATA:-}" ]] && COMMON+=(--data "$DATA")

usage() {
  cat << 'USAGE'
Actions:
  test                      the whole test suite on CPU (decoding, losses, data, trainer, analysis)
  pair-check                tokenizer / vocabulary / chat-template checks for TARGET and DRAFT
  check                     all correctness checks on the real models (float32, 20 prompts)
  references                target outputs for 300 GSM8K test prompts, greedy and sampling (once)
  baseline                  Task 1: real loop on the untrained draft + replayed gamma sweep
  score CKPT NAME METHOD SEED   acceptance numbers for one trained draft (appends to results/scores.csv)
  score-all DIR             score every trained draft found under DIR (any folder layout)
  time [CKPT NAME METHOD SEED]  wall-clock speedup (untrained draft if no checkpoint is given)
  plots                     all evaluation figures, the gamma = 4 summary table and the failure analysis
  failure-analysis          rejection rate by token type and position, from results/token_logs
USAGE
}

case "${1:-help}" in
  test)
    "$PY" -m pytest -q ;;
  pair-check)
    "$PY" -m src.evaluate pair-check "${COMMON[@]}" --draft "$DRAFT" ;;
  check)
    "$PY" -m src.evaluate check "${COMMON[@]}" --draft "$DRAFT" --dtype float32 --n-prompts "$CHECK_PROMPTS" \
      --hf-assisted --out "$RESULTS/check_report.json" ;;
  references)
    "$PY" -m src.evaluate references "${COMMON[@]}" --n-prompts 300 --max-new-tokens 256 --batch-size "$REF_BATCH" ;;
  baseline)
    "$PY" -m src.evaluate decode "${COMMON[@]}" --draft "$DRAFT" --name untrained --method untrained \
      --gammas 1 2 4 6 8 --n-prompts "$DECODE_PROMPTS" --out "$RESULTS/decode.csv" --token-log "$RESULTS/token_logs"
    "$PY" -m src.evaluate score "${COMMON[@]}" --draft "$DRAFT" --name untrained --method untrained \
      --out "$RESULTS/scores.csv" --token-log "$RESULTS/token_logs" --batch-size "$SCORE_BATCH" ;;
  score)
    [[ $# -eq 5 ]] || { echo "usage: bash run.sh score CKPT NAME METHOD SEED"; exit 1; }
    "$PY" -m src.evaluate score "${COMMON[@]}" --draft "$2" --name "$3" --method "$4" --train-seed "$5" \
      --out "$RESULTS/scores.csv" --token-log "$RESULTS/token_logs" --batch-size "$SCORE_BATCH" ;;
  score-all)
    dir="${2:?usage: bash run.sh score-all DIR   (any layout; see src/find_checkpoints.py)}"
    mapfile -t CKPTS < <("$PY" -m src.find_checkpoints "$dir")
    for line in "${CKPTS[@]}"; do
      IFS=$'\t' read -r ckpt name method seed <<< "$line"
      if [[ -f "$RESULTS/scores.csv" ]] && grep -q "^$name," "$RESULTS/scores.csv"; then
        echo "skip $name (already scored)"; continue
      fi
      bash "$0" score "$ckpt" "$name" "$method" "$seed" < /dev/null
    done ;;
  time)
    if [[ $# -ge 5 ]]; then extra=(--draft "$2" --name "$3" --method "$4" --train-seed "$5");
    else extra=(--draft "$DRAFT" --name untrained --method untrained); fi
    "$PY" -m src.evaluate time "${COMMON[@]}" "${extra[@]}" --gammas 1 2 3 4 6 8 --n-prompts "$TIME_PROMPTS" \
      --repeats "$TIME_REPEATS" --out "$RESULTS/timing.csv" ;;
  plots)
    figs="docs/reports/figures"
    [[ -f "$RESULTS/decode.csv" ]] && "$PY" -m src.plot_decoding task1 --decode "$RESULTS/decode.csv" --out-dir "$figs"
    [[ -f "$RESULTS/scores.csv" ]] && "$PY" -m src.plot_decoding expb --scores "$RESULTS/scores.csv" --out-dir "$figs"
    [[ -f "$RESULTS/scores.csv" ]] && "$PY" -m src.plot_decoding table --scores "$RESULTS/scores.csv" --gamma 4 --out-dir "$figs"
    [[ -f "$RESULTS/timing.csv" ]] && "$PY" -m src.plot_decoding speedup --timing "$RESULTS/timing.csv" --out-dir "$figs"
    [[ -d "$RESULTS/token_logs" ]] && bash "$0" failure-analysis
    true ;;
  failure-analysis)
    "$PY" -m src.failure_analysis --logs "$RESULTS/token_logs" --out docs/reports/failure_analysis ;;
  help|-h|--help) usage ;;
  *) usage; exit 1 ;;
esac
