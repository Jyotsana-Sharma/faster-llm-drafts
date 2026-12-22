# Evaluation guide

How to reproduce the speculative-decoding evaluation: correctness checks, the Task 1 baseline, scoring of every
trained draft (Experiments A and B), wall-clock timing, figures and the failure analysis.

All evaluation uses the setting the drafts were trained for: target Qwen2.5-3B-Instruct, the training prompt
format (the question alone as the user turn of Qwen's chat template, `--prompt-style plain`) and the 300-question
held-out GSM8K test split in `data/splits/test_prompts.jsonl`. `pair-check` confirms that our prompt token ids equal
those of the training records.

## On Kaggle (2 × T4)

One notebook session runs everything.

1. Upload the repository as a Kaggle Dataset.
2. Upload the nine trained drafts as a second Dataset, as folders or zips. Any layout works:
   `python -m src.find_checkpoints /kaggle/input` lists what it finds and how it names each draft
   (`kd_seed0`, `mask_seed1`, ...).
3. Create a notebook with **File → Import Notebook** and choose `notebooks/kaggle_evaluation.ipynb`.
4. Settings: **Accelerator → GPU T4 x2**, **Internet → On**. Attach both datasets with **Add Input**.
5. **Save Version → Save & Run All**. The full run takes about 4 hours; scoring is about 14 minutes per draft.
6. Download `results/evaluation_outputs.zip` from the version's **Output**.

What `scripts/kaggle_evaluation.sh` does differently from `run.sh`:

- **Both GPUs at once:** greedy work on GPU 0 and sampling work on GPU 1, then the CSVs are merged.
- **Batched reference answers** (16 prompts at a time). The log reports how many greedy outputs match the
  one-at-a-time loop; a rare difference is a floating-point tie.
- **float16 on T4 and P100.** If float16 overflows (inf or NaN logits), that model is reloaded in float32.
- **The float32 lossless check uses the 1.5B target**, because the 3B target does not fit a 16 GB T4 in float32
  next to the draft. The check tests the decoding code, which is the same for any target.
- **Smaller real-loop runs:** 30 prompts for Task 1, and 10 prompts with γ ∈ {1, 2, 4} for timing. Replayed numbers
  use all 300 test prompts.

Steps can be run on their own, for example `STEPS="score-all plots package" bash scripts/kaggle_evaluation.sh`.
Drafts already in `results/scores.csv` are skipped.

## On a GPU server or HPC

```bash
pip install -r requirements.txt                     # keep the cluster's CUDA build of torch if it has one
python scripts/download_assets.py --out assets      # on a node with internet
export HF_HOME=$PWD/assets/hf_cache
bash run.sh test
```

| Step | Command | What to check |
| --- | --- | --- |
| 1 | `bash run.sh pair-check` | `"ok": true`: same tokenizer, shared vocabulary, prompt ids equal to the training records |
| 2 | `bash run.sh check` | "all required checks passed"; report in `results/check_report.json` |
| 3 | `bash run.sh references` | the target's GSM8K accuracy is printed; answers in `results/references/` |
| 4 | `bash run.sh baseline` | `lossless` and `replay-agree` at or near 1.000 in greedy rows |
| 5 | `bash run.sh score-all checkpoints` | one block of rows per draft in `results/scores.csv` |
| 6 | `bash run.sh time` (and `time CKPT NAME METHOD SEED`) | speedup per γ in `results/timing.csv` |
| 7 | `bash run.sh plots` | figures in `docs/reports/figures/` and `docs/reports/failure_analysis/` |

Slurm versions of steps 1–6 are in `scripts/slurm/baseline.sbatch` and `scripts/slurm/evaluate.sbatch` (edit the
account and environment lines first). If scoring runs out of GPU memory, set `SCORE_BATCH=2`.

**If `check` reports a lossless mismatch,** look at `target_top2_gap` in the report. A gap near 0 means the two runs
disagreed only at a floating-point tie, where the target was almost exactly undecided between two tokens; this is
expected in bf16 and float16, which is why `check` runs in float32. A mismatch with a large gap is a real bug.

## How the numbers are defined

| Column | Meaning |
| --- | --- |
| `alpha_hat` | accepted ÷ checked draft tokens. "Checked" counts accepted tokens plus the first rejected token of each round: the per-token acceptance probability |
| `draft_token_acceptance` | accepted ÷ proposed draft tokens. Lower than `alpha_hat`, and it falls as γ grows, because tokens after a rejection are discarded unjudged |
| `alpha_all_positions` | mean acceptance probability over every position of the target's outputs (Leviathan et al.'s α), used for the formula curve |
| `alpha_analytic` | mean exact acceptance probability over checked positions (sampling: Σ min(p, q)); should match `alpha_hat` |
| `tokens_per_call` | generated tokens ÷ target forward passes |
| `predicted_*` | the formula (1 − α^(γ+1)) / (1 − α) with the α named in the column |
| `source` | `decode` (real loop) or `replay` (exact replay of the trace, `src/acceptance.py`) |

The measured tokens per pass sit slightly below the formula because acceptance is not independent across
positions: rejections cluster at the start of answers and at word choices, so long runs of accepted tokens are
rarer than the formula assumes.

## Why most numbers come from a replay

Running the real loop for 10 drafts × 7 values of γ × 2 modes × 300 prompts would take days. A draft token is
judged only when every earlier token in its round matched the output, so the whole accept/reject trace can be
recovered from one teacher-forced pass of both models over the target's answer. In greedy mode the replay
reproduces the real loop's counts exactly (checked by `baseline` as `replay-agree`); in sampling mode it reproduces
their distribution. The real loop is used for the Task 1 baseline, the lossless check and all timing.
