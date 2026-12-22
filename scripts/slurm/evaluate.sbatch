#!/bin/bash
# Score every trained draft in checkpoints/ and time one seed per method.
# Usage: sbatch scripts/slurm/evaluate.sbatch            (expects results/references from the baseline job)
#SBATCH --job-name=specdec-eval
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
##SBATCH --account=YOUR_ACCOUNT
##SBATCH --partition=YOUR_GPU_PARTITION

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs
# --- environment (edit, same as the baseline job) ---------------------------------------
# source ~/miniconda3/etc/profile.d/conda.sh && conda activate specdec
# export HF_HOME=$PWD/assets/hf_cache
# export DATA=$PWD/assets/gsm8k_test.jsonl
# ---------------------------------------------------------------------------------------

bash run.sh score-all checkpoints      # about a minute per checkpoint (estimate); skips ones already scored
for method in kd mask tv; do            # wall-clock for seed 0 of each method
  ckpt="checkpoints/${method}_seed0"
  [[ -d "$ckpt" ]] && bash run.sh time "$ckpt" "${method}_seed0" "$method" 0
done
bash run.sh plots
