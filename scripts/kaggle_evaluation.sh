#!/usr/bin/env bash
# Full evaluation on Kaggle (Accelerator: "GPU T4 x2", or a single GPU). Run from the repo root.
#
#   bash scripts/kaggle_evaluation.sh                          # checks, references, Task 1, timing, plots
#   STEPS="score-all" CKPT_DIR=/kaggle/input bash scripts/kaggle_evaluation.sh   # score every trained draft found
#   STEPS="time-all" CKPT_DIR=/kaggle/input bash scripts/kaggle_evaluation.sh    # timing for seed 0 of each method
# Checkpoints can be in any layout (checkpoints/mask/seed-0/model, kd_seed0, extracted zips ...):
# src/find_checkpoints.py names them <method>_seed<k>.
#
# With two GPUs, greedy work runs on GPU 0 and sampling work on GPU 1 at the same time.
# Settings (environment variables, defaults in brackets):
#   TARGET [Qwen/Qwen2.5-3B-Instruct, the target all drafts were trained against]  DRAFT [Qwen/Qwen2.5-0.5B-Instruct]
#   DTYPE [auto]  PROMPT_STYLE [plain = training prompt format]  DATA [data/splits/test_prompts.jsonl = test split]
#   N_PROMPTS [300] test prompts   REF_BATCH [16]   SCORE_BATCH [4]
#   DECODE_PROMPTS [30] real-loop prompts for Task 1   TIME_PROMPTS [10]   TIME_REPEATS [2]   TIME_GAMMAS [1 2 4]
#   CHECK_PROMPTS [10]
#   RESULTS [results]   STEPS [pair-check check references baseline time plots package]
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PYTHON_BIN:-python}"
TARGET="${TARGET:-Qwen/Qwen2.5-3B-Instruct}"
DRAFT="${DRAFT:-Qwen/Qwen2.5-0.5B-Instruct}"
DTYPE="${DTYPE:-auto}"
RESULTS="${RESULTS:-results}"
REF_DIR="$RESULTS/references"
N_PROMPTS="${N_PROMPTS:-300}"
REF_BATCH="${REF_BATCH:-16}"
SCORE_BATCH="${SCORE_BATCH:-4}"
DECODE_PROMPTS="${DECODE_PROMPTS:-30}"
TIME_PROMPTS="${TIME_PROMPTS:-10}"
TIME_REPEATS="${TIME_REPEATS:-2}"
TIME_GAMMAS="${TIME_GAMMAS:-1 2 4}"
PROMPT_STYLE="${PROMPT_STYLE:-plain}"
DATA="${DATA:-data/splits/test_prompts.jsonl}"
CHECK_PROMPTS="${CHECK_PROMPTS:-10}"
# The lossless check runs in float32. The 3B target does not fit a 16 GB T4 in float32 next to the draft, so on
# Kaggle the check uses the 1.5B target: it tests the decoding code, which is identical for any target.
CHECK_TARGET="${CHECK_TARGET:-Qwen/Qwen2.5-1.5B-Instruct}"
STEPS="${STEPS:-pair-check check references baseline time plots package}"
export CHECK_TARGET STEPS

mkdir -p "$RESULTS" logs
COMMON=(--target "$TARGET" --dtype "$DTYPE" --ref-dir "$REF_DIR" --prompt-style "$PROMPT_STYLE")
[[ -n "$DATA" ]] && COMMON+=(--data "$DATA")

NGPU="${FORCE_NGPU:-$("$PY" -c "import torch; print(torch.cuda.device_count())")}"   # FORCE_NGPU: tests only
if [[ "$NGPU" -lt 1 ]]; then
  echo "No GPU found. In the Kaggle notebook: Settings > Accelerator > GPU T4 x2, then restart."
  exit 1
fi
"$PY" -c "import torch; [print(f'GPU {i}: {torch.cuda.get_device_name(i)}') for i in range(torch.cuda.device_count())]"
echo "target: $TARGET   draft: $DRAFT   dtype: $DTYPE   prompts: $PROMPT_STYLE from ${DATA:-GSM8K}   steps: $STEPS"

ev() { "$PY" -m src.evaluate "$@"; }
stamp() { echo "[$(date +%H:%M:%S)] $*"; }
quiet() { grep -v -i "warn" || true; }   # hide library warnings; never fails the pipeline itself

# Download models and GSM8K once, before any parallel step (two processes downloading at once can clash).
stamp "prefetching models and data"
"$PY" - "$TARGET" "$DRAFT" "${DATA:-}" << 'PYEOF' 2>&1 | quiet
import os, sys
target, draft, data = sys.argv[1:4]
from huggingface_hub import snapshot_download
check_target = os.environ.get("CHECK_TARGET", "")
steps = os.environ.get("STEPS", "")
for name in (target, draft) + ((check_target,) if "check" in steps.split() and check_target else ()):
    if not os.path.isdir(name):
        snapshot_download(name, allow_patterns=["*.json", "*.safetensors", "*.txt", "merges.txt"])
try:  # GSM8K is only needed for the accuracy sanity check (answers for B's test split)
    from datasets import load_dataset
    load_dataset("openai/gsm8k", "main", split="test")
except Exception as err:
    print("GSM8K not downloaded (accuracy check will be skipped):", type(err).__name__)
print("prefetch done")
PYEOF

# run_modes CMD OUT ARGS...  Run CMD for greedy and sampling. Two GPUs: in parallel, one mode each,
# writing OUT_greedy / OUT_sample and merging them into OUT. One GPU: both modes in one process.
# OUT is "-" for commands that write their own files (references).
run_modes() {
  local cmd=$1 out=$2
  shift 2
  if [[ "$NGPU" -ge 2 ]]; then
    local og=() os=()
    if [[ "$out" != "-" ]]; then og=(--out "${out%.csv}_greedy.part.csv"); os=(--out "${out%.csv}_sample.part.csv"); fi
    CUDA_VISIBLE_DEVICES=0 ev "$cmd" "$@" --modes greedy "${og[@]}" > "logs/${cmd}_greedy.log" 2>&1 &
    local p0=$!
    CUDA_VISIBLE_DEVICES=1 ev "$cmd" "$@" --modes sample "${os[@]}" > "logs/${cmd}_sample.log" 2>&1 &
    local p1=$!
    stamp "$cmd running on 2 GPUs (progress: tail -f logs/${cmd}_greedy.log logs/${cmd}_sample.log)"
    local failed=0
    wait "$p0" || failed=1
    wait "$p1" || failed=1
    quiet < "logs/${cmd}_greedy.log" | tail -n 9
    quiet < "logs/${cmd}_sample.log" | tail -n 9
    if [[ $failed -ne 0 ]]; then stamp "$cmd FAILED, see logs/${cmd}_*.log"; exit 1; fi
    if [[ "$out" != "-" ]]; then
      ev merge --inputs "${og[1]}" "${os[1]}" --out "$out"
      rm -f "${og[1]}" "${os[1]}"
    fi
  else
    local o=()
    [[ "$out" != "-" ]] && o=(--out "$out")
    ev "$cmd" "$@" --modes greedy sample "${o[@]}" 2>&1 | tee "logs/${cmd}.log" | quiet
  fi
}

for step in $STEPS; do
  stamp "=== $step ==="
  case "$step" in
    pair-check)
      CUDA_VISIBLE_DEVICES=0 ev pair-check "${COMMON[@]}" --draft "$DRAFT" \
        --format-check "${FORMAT_CHECK-data/samples/val_sample.jsonl}" 2>&1 | quiet ;;
    check)
      CUDA_VISIBLE_DEVICES=0 ev check "${COMMON[@]}" --target "$CHECK_TARGET" --draft "$DRAFT" --dtype float32 \
        --n-prompts "$CHECK_PROMPTS" \
        --max-new-tokens 96 --out "$RESULTS/check_report.json" 2>&1 | quiet | tail -n 30 ;;
    references)
      run_modes references - "${COMMON[@]}" --n-prompts "$N_PROMPTS" --max-new-tokens 256 --batch-size "$REF_BATCH" ;;
    baseline)
      run_modes decode "$RESULTS/decode.csv" "${COMMON[@]}" --draft "$DRAFT" --name untrained --method untrained \
        --gammas 1 2 4 6 8 --n-prompts "$DECODE_PROMPTS" --batch-size "$SCORE_BATCH"
      run_modes score "$RESULTS/scores.csv" "${COMMON[@]}" --draft "$DRAFT" --name untrained --method untrained \
        --batch-size "$SCORE_BATCH" --token-log "$RESULTS/token_logs" ;;
    score-all)
      dir="${CKPT_DIR:?set CKPT_DIR to the folder that holds the trained drafts (any layout)}"
      mapfile -t CKPTS < <("$PY" -m src.find_checkpoints "$dir")
      stamp "found ${#CKPTS[@]} checkpoints under $dir"
      for line in "${CKPTS[@]}"; do
        IFS=$'\t' read -r ckpt name method seed <<< "$line"
        if [[ -f "$RESULTS/scores.csv" ]] && grep -q "^$name," "$RESULTS/scores.csv"; then
          stamp "skip $name (already scored)"; continue
        fi
        stamp "scoring $name  <-  $ckpt"
        run_modes score "$RESULTS/scores.csv" "${COMMON[@]}" --draft "$ckpt" --name "$name" --method "$method" \
          --train-seed "$seed" --batch-size "$SCORE_BATCH" --token-log "$RESULTS/token_logs" < /dev/null
      done ;;
    time-all)
      dir="${CKPT_DIR:?set CKPT_DIR to the folder that holds the trained drafts (any layout)}"
      mapfile -t CKPTS < <("$PY" -m src.find_checkpoints "$dir")
      for line in "${CKPTS[@]}"; do
        IFS=$'\t' read -r ckpt name method seed <<< "$line"
        [[ "$seed" == "0" ]] || continue
        stamp "timing $name"
        CUDA_VISIBLE_DEVICES=0 ev time "${COMMON[@]}" --draft "$ckpt" --name "$name" --method "$method" \
          --train-seed "$seed" --gammas $TIME_GAMMAS --n-prompts "$TIME_PROMPTS" --repeats "$TIME_REPEATS" \
          --out "$RESULTS/timing.csv" < /dev/null 2>&1 | quiet
      done ;;
    time)
      # Both models on one GPU, nothing else running, so timings are fair.
      if [[ -n "${TIME_CKPT:-}" ]]; then
        name="$(basename "${TIME_CKPT%/}")"
        extra=(--draft "$TIME_CKPT" --name "$name" --method "${name%_seed*}" --train-seed "${name##*_seed}")
      else
        extra=(--draft "$DRAFT" --name untrained --method untrained)
      fi
      CUDA_VISIBLE_DEVICES=0 ev time "${COMMON[@]}" "${extra[@]}" --gammas $TIME_GAMMAS --n-prompts "$TIME_PROMPTS" \
        --repeats "$TIME_REPEATS" --out "$RESULTS/timing.csv" 2>&1 | quiet ;;
    plots)
      figs="docs/reports/figures"
      [[ -f "$RESULTS/decode.csv" ]] && "$PY" -m src.plot_decoding task1 --decode "$RESULTS/decode.csv" --out-dir "$figs"
      [[ -f "$RESULTS/scores.csv" ]] && "$PY" -m src.plot_decoding expb --scores "$RESULTS/scores.csv" --out-dir "$figs"
      [[ -f "$RESULTS/scores.csv" ]] && "$PY" -m src.plot_decoding table --scores "$RESULTS/scores.csv" --gamma 4 --out-dir "$figs"
      [[ -f "$RESULTS/timing.csv" ]] && "$PY" -m src.plot_decoding speedup --timing "$RESULTS/timing.csv" --out-dir "$figs"
      [[ -d "$RESULTS/token_logs" ]] && "$PY" -m src.failure_analysis --logs "$RESULTS/token_logs" \
        --out docs/reports/failure_analysis
      true ;;
    package)
      "$PY" - "$RESULTS" << 'PYEOF'
import shutil, sys, tempfile, pathlib
results = pathlib.Path(sys.argv[1])
with tempfile.TemporaryDirectory() as tmp:
    root = pathlib.Path(tmp) / "evaluation_outputs"
    shutil.copytree(results, root / "results", ignore=shutil.ignore_patterns("*.zip"))
    if pathlib.Path("docs/reports").exists():
        shutil.copytree("docs/reports", root / "docs_reports")
    if pathlib.Path("logs").exists():
        shutil.copytree("logs", root / "logs")
    archive = shutil.make_archive(str(results / "evaluation_outputs"), "zip", tmp, "evaluation_outputs")
print("download this file from the Output panel:", archive)
PYEOF
      ;;
    *) echo "unknown step: $step"; exit 1 ;;
  esac
done
stamp "done"
