#!/usr/bin/env bash
# Data preparation, teacher generation, LR sweep and training (standard distillation and Methods A and B).
# Execute from anywhere; cwd moves to repository root for stable relative paths.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

usage() {
  cat <<'EOF'
Usage: bash scripts/train.sh [tests|check-tokenizers|prepare|generate-train|generate-val|generate-on-policy|lr-sweep|lr-dry-run|train-kd|train-mask|train-tv|train-all]

Set TARGET_MODEL=Qwen/Qwen2.5-1.5B-Instruct, USE_LORA=1 on T4 (use the same choice for every run).
Set OUTPUT_ROOT=/persistent/checkpoints for HPC or Colab.
Optional: DATA_DIR=data, BATCH_SIZE=4, GRAD_ACC=8, GEN_BATCH_SIZE=32 (generation only).
The training jobs require data/generated/train.jsonl and val.jsonl.
The training jobs require a completed configs/selected_lr.json, created by lr-sweep.
EOF
}
command="${1:-}"
if [[ -z "$command" ]]; then usage; exit 2; fi
TARGET_MODEL="${TARGET_MODEL:-Qwen/Qwen2.5-3B-Instruct}"
DRAFT_MODEL="${DRAFT_MODEL:-Qwen/Qwen2.5-0.5B-Instruct}"
DATA_DIR="${DATA_DIR:-data}"
OUTPUT_ROOT="${OUTPUT_ROOT:-checkpoints}"
extra=()
if [[ "${USE_LORA:-0}" == "1" ]]; then
  extra+=(--lora --precision fp16)
  BATCH_SIZE="${BATCH_SIZE:-1}"
  GRAD_ACC="${GRAD_ACC:-32}"
fi
if [[ -n "${BATCH_SIZE:-}" ]]; then extra+=(--batch-size "$BATCH_SIZE"); fi
if [[ -n "${GRAD_ACC:-}" ]]; then extra+=(--gradient-accumulation "$GRAD_ACC"); fi

selected_lr() {
  if [[ ! -f configs/selected_lr.json ]]; then
    echo "Missing configs/selected_lr.json; run lr-sweep first." >&2
    exit 2
  fi
  python - <<'PY'
import json
print(json.load(open('configs/selected_lr.json'))['selected_lr'])
PY
}

run_method() {
  local method="$1" seed="$2" lr="$3"
  python -m src.train --config configs/train.json \
    --loss "$method" --seed "$seed" --learning-rate "$lr" \
    --draft-model "$DRAFT_MODEL" --target-model "$TARGET_MODEL" \
    --train-data "$DATA_DIR/generated/train.jsonl" \
    --validation-data "$DATA_DIR/generated/val.jsonl" \
    --output-root "$OUTPUT_ROOT" "${extra[@]}"
}

case "$command" in
  tests) python -m pytest -q ;;
  check-tokenizers)
    python -m src.data check-tokenizers --draft-model "$DRAFT_MODEL" --target-model "$TARGET_MODEL" ;;
  prepare) python -m src.data prepare --output-dir "$DATA_DIR" --seed 42 ;;
  generate-train|generate-val|generate-on-policy)
    split=train; [[ "$command" == "generate-val" ]] && split=val
    source=target; [[ "$command" == "generate-on-policy" ]] && source=draft
    python -m src.data generate --split "$split" --answer-source "$source" --data-dir "$DATA_DIR" \
      --draft-model "$DRAFT_MODEL" --target-model "$TARGET_MODEL" \
      --batch-size "${GEN_BATCH_SIZE:-32}" ;;
  lr-dry-run) python -m src.lr_sweep --dry-run ;;
  lr-sweep)
    python -m src.lr_sweep --run --output-root "$OUTPUT_ROOT/lr_sweep" \
      --target-model "$TARGET_MODEL" --draft-model "$DRAFT_MODEL" \
      --train-data "$DATA_DIR/generated/train.jsonl" --validation-data "$DATA_DIR/generated/val.jsonl" \
      "${extra[@]}" ;;
  train-kd|train-mask|train-tv)
    method="${command#train-}"
    lr="$(selected_lr)"
    for seed in 0 1 2; do run_method "$method" "$seed" "$lr"; done ;;
  train-all)
    lr="$(selected_lr)"
    for method in kd mask tv; do
      for seed in 0 1 2; do run_method "$method" "$seed" "$lr"; done
    done ;;
  *) usage; exit 2 ;;
esac
