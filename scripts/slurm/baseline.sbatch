#!/bin/bash
# Correctness checks, target references, Task 1 baseline, baseline timing.
# Edit the account/partition lines and the environment block for your HPC setup.
#SBATCH --job-name=specdec-baseline
#SBATCH --gres=gpu:1                 # an A100 is assumed; on a smaller GPU use TARGET=Qwen/Qwen2.5-1.5B-Instruct
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
##SBATCH --account=YOUR_ACCOUNT
##SBATCH --partition=YOUR_GPU_PARTITION

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs

# --- environment (edit) ---------------------------------------------------------------
# module purge
# source ~/miniconda3/etc/profile.d/conda.sh && conda activate specdec
# export HF_HOME=$PWD/assets/hf_cache        # if the node has no internet
# export DATA=$PWD/assets/gsm8k_test.jsonl
# ---------------------------------------------------------------------------------------

nvidia-smi
bash run.sh test
bash run.sh pair-check
bash run.sh check            # stops the job if a required check fails
bash run.sh references       # rough estimate: 20 to 40 min per mode for the 3B target
bash run.sh baseline         # real loop on 50 prompts + replayed sweep on 300
bash run.sh time             # untrained draft, 20 prompts, 3 repeats
bash run.sh plots
