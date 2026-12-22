# Faster LLM Drafts

**Disagreement-focused distillation for speculative decoding.**

Speculative decoding speeds up a large language model by letting a small *draft* model propose several tokens that
the large *target* model then checks in a single forward pass. How much faster it runs depends on how often the
target accepts the draft's tokens. This project distills **Qwen2.5-0.5B-Instruct** into a better draft for
**Qwen2.5-3B-Instruct** on GSM8K and asks a simple question: at the same training budget, is it better to focus the
distillation loss on the tokens where the two models disagree, which are exactly the tokens that get rejected?

**Answer: no.** Standard distillation gives the highest acceptance at every draft length, in both greedy and
sampling mode. Focusing on disagreements fixes no more of the rejected tokens, and it makes the draft forget tokens
it already got right. In sampling mode the focused drafts end up *worse* than the untrained one.

## Highlights

- **Speculative decoding implemented from scratch** (greedy and sampling, with a KV cache), verified to reproduce
  the target's output exactly in float32 and to match the acceptance rate Σ min(p, q) predicts.
- **Exact trace replay**, which scores every checkpoint at every draft length from a single teacher-forced pass
  instead of days of decoding (exact in greedy mode, exact in distribution in sampling mode).
- **A controlled comparison** of three distillation losses (standard KL, a hard top-token disagreement mask, and
  soft total-variation weights), each trained with 3 seeds at an identical budget.
- **A position-by-position failure analysis** of which tokens training fixes and which it breaks.

## Results

Speculative decoding with the Qwen2.5-3B-Instruct target on 300 held-out GSM8K test questions, at draft length
γ = 4. Trained drafts show the mean ± standard deviation over 3 training seeds. α is the acceptance rate over all
positions of the target's answers; tokens per pass is generated tokens ÷ target forward passes.

| Draft | Greedy α | Greedy tokens / pass | Sampling α | Sampling tokens / pass |
| --- | --- | --- | --- | --- |
| Untrained Qwen2.5-0.5B-Instruct | 0.929 | 4.264 | 0.907 | 4.067 |
| Standard distillation | **0.935** | **4.312 ± 0.001** | **0.912** | **4.109 ± 0.002** |
| Method A: hard disagreement mask | 0.933 | 4.295 ± 0.003 | 0.898 | 3.996 ± 0.002 |
| Method B: soft TV weights | 0.934 | 4.302 ± 0.001 | 0.904 | 4.046 ± 0.002 |

<p align="center">
  <img src="docs/reports/figures/expB_gain_vs_untrained.png" width="85%" alt="Change in tokens per target pass relative to the untrained draft, by draft length, in greedy and sampling mode">
</p>

- **Standard distillation wins at every draft length.** At γ = 8 it adds 2.1% (greedy) and 2.0% (sampling) tokens
  per pass over the untrained draft. In sampling mode the hard mask is 3.0% *below* the untrained draft, and the TV
  weights 0.9% below.
- **Why focusing fails.** In greedy mode the hard mask fixes no more of the untrained draft's rejected tokens than
  standard distillation does (19.9% each), but it breaks more of the accepted ones (1.16% vs 0.96%). In sampling
  mode it gains most on the hardest 4% of positions, then loses 3.8–4.6 points of acceptance on the 27% of positions
  that were already mostly accepted. Sampling acceptance depends on the whole distribution at every position, so
  down-weighting the positions where the models already agree lets the draft drift there.
- **Wall clock.** On a Tesla T4 (float16, batch size 1) speculative decoding runs 1.17–1.20× faster at γ = 4, close
  to the formula with the measured draft/target cost ratio c = 0.65. Because one 0.5B draft pass costs about two
  thirds of a 3B target pass, the speedup is capped near 1.2× even with α ≈ 0.93.
- **Baseline reproduction.** The real decoding loop matches the expected tokens per pass,
  (1 − α^(γ+1)) / (1 − α), within 0.3% for γ ≤ 2. The formula overestimates by up to 3–4% at γ = 8 because rejections
  cluster at the start of answers and at word choices.

<p align="center">
  <img src="docs/reports/failure_analysis/expA_where_acceptance_changes.png" width="85%" alt="Where training changes acceptance relative to the untrained draft: fixed and broken positions in greedy mode, and change by difficulty in sampling mode">
</p>

All numbers are in [`results/`](results/README.md); figures and the failure analysis are in
[`docs/reports/`](docs/reports/). [`notebooks/results.ipynb`](notebooks/results.ipynb) is an executed notebook that
rebuilds every table and figure above from these files, on CPU in a few seconds.

## Method

**Speculative decoding.** The draft proposes γ tokens. The target scores them in one pass and accepts draft token
x with probability min(1, p(x)/q(x)). At the first rejection, it samples a replacement from the normalised
max(0, p − q), so outputs follow the target's distribution exactly; in greedy mode they equal the target's own
greedy output. We report the per-token acceptance rate α̂ = accepted ÷ checked draft tokens and tokens per target
pass, and compare them with Leviathan et al.'s expected (1 − α^(γ+1)) / (1 − α).

**Distillation losses.** Every draft is trained on the target's own greedy answers to the GSM8K training questions,
with the frozen target computing its probabilities on the fly. The three losses are the same KL(p_t ‖ q_t), weighted
per position:

| Method | Weight at answer position t |
| --- | --- |
| Standard distillation | 1 |
| Method A: hard mask | 1 where the top tokens differ (the positions greedy decoding rejects), 0.1 elsewhere |
| Method B: soft weights | TV(p_t, q_t), exactly the probability that speculative sampling rejects the draft token |

The weights are normalised to average 1 in every micro-batch, so all methods share the same loss scale. All nine
runs use the same data, AdamW at a constant 1e-5, 436 steps of 32 sequences, bf16 full fine-tuning and seeds
0–2 (about 15 minutes per run on an A100). Details are in [`docs/LOSSES.md`](docs/LOSSES.md).

## Experimental setup

| | |
| --- | --- |
| **Dataset** | [GSM8K](https://huggingface.co/datasets/openai/gsm8k) (`main`). The 7,473 training questions are split into 6,973 for training and 500 for validation, and 300 of the 1,319 test questions form the test set (random, seed 42; `data/splits/manifest.json`). Official reference answers are never used: the training targets are the target model's own answers (no sampling, at most 256 new tokens). |
| **Models** | Draft (trained): [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct). Target (frozen): [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct). The two share a tokenizer and chat template, and every prompt is the question alone as the user turn. |
| **Training** | Full fine-tuning in bf16: AdamW, constant learning rate 1e-5 (chosen over 3e-5 on standard distillation), weight decay 0.01, gradient clipping 1.0, 2 epochs = 436 optimizer steps of 32 sequences (micro-batch 4 × accumulation 8), max length 1,024, gradient checkpointing, seeds 0, 1, 2. Identical for all methods (`configs/`); each run's full config and metrics are in `results/training/`. |
| **Evaluation** | 300 test prompts, at most 256 new tokens, greedy and sampling (temperature 1.0 for both models), γ ∈ {1, …, 6, 8}. Acceptance and tokens per pass come from the exact trace replay on all 300 prompts. The real decoding loop runs on 30 prompts (Task 1); timing uses 10 prompts × 2 repeats at batch size 1. |
| **Compute** | Training on one NVIDIA A100 40 GB: 15–16 minutes and 13.7 GB peak memory per run, about 2.5 GPU-hours for all nine runs plus the learning-rate check. Evaluation on Kaggle with 2 × Tesla T4 (float16): about 4 hours. Correctness checks run in float32. |
| **Software** | Python 3.10+, PyTorch 2.8, Transformers 4.57 (see `requirements.txt`). |

## Repository structure

```
src/
  decoding.py           speculative decoding (greedy, sampling, KV cache), autoregressive and batched generation
  acceptance.py         exact replay of the accept/reject trace from one teacher-forced pass
  evaluate.py           evaluation CLI: pair-check, check, references, decode, score, time, merge
  models.py             model and tokenizer loading, precision choice, vocabulary checks
  prompts.py            prompt format and GSM8K loading
  find_checkpoints.py   finds trained drafts in any folder layout and names them <method>_seed<k>
  plot_decoding.py      Task 1 and Experiment B figures, summary table
  failure_analysis.py   where acceptance changes, and which tokens are still rejected (type, position, examples)
  data.py               GSM8K splits and generation of the target's training answers
  losses.py             distillation losses and disagreement weights
  train.py              equal-budget distillation trainer (--loss kd | mask | tv)
  lr_sweep.py           learning-rate selection
  training_report.py    training summary tables from each run's training_metrics.json
  analysis.py           token categories and a per-proposal log analysis
configs/                trainer defaults, selected learning rate, one config per run
data/splits/            train / validation / test questions with SHA-256 manifest
results/                evaluation CSVs and the training record of all 9 runs
docs/                   evaluation guide, loss definitions, figures and tables (docs/reports/)
scripts/                training pipeline, Kaggle evaluation, Slurm jobs, asset download
notebooks/              results.ipynb (executed summary of all results), loss validation, Kaggle evaluation
tests/                  95 CPU tests on tiny random models
run.sh                  evaluation entry point
```

## Installation

```bash
git clone https://github.com/Jyotsana-Sharma/faster-llm-drafts.git
cd faster-llm-drafts
pip install -r requirements.txt     # install the CUDA build of torch for your GPU first
bash run.sh test                    # 95 tests on CPU, under a minute
```

Requires Python 3.10+ and `transformers` 4.52–4.57. Training uses an A100 (40 GB); the evaluation runs on a
single 16 GB GPU (T4 or better).

## Reproducing the results

**1. Data.** `data/splits/` holds the exact splits used (6,973 training, 500 validation and 300 test questions;
SHA-256 hashes in `manifest.json`). Generate the target's answers to the training and validation questions:

```bash
bash scripts/train.sh generate-train     # written to data/generated/ (not committed)
bash scripts/train.sh generate-val
```

**2. Training** (about 15 minutes per run on an A100):

```bash
bash scripts/train.sh lr-sweep           # compares 1e-5 and 3e-5 on standard distillation
bash scripts/train.sh train-all          # kd, mask and tv, seeds 0, 1 and 2, into checkpoints/
python -m src.training_report --checkpoint-root checkpoints --output-dir docs/reports
```

**3. Evaluation:**

```bash
bash run.sh pair-check                   # tokenizers, shared vocabulary, prompt ids identical to the training data
bash run.sh check                        # lossless and replay checks in float32
bash run.sh references                   # the target's answers to the 300 test questions
bash run.sh baseline                     # Task 1: real decoding loop and formula check, untrained draft
bash run.sh score-all checkpoints        # every trained draft, greedy and sampling, γ from 1 to 8
bash run.sh time                         # wall-clock speedup
bash run.sh plots                        # figures, γ = 4 table and failure analysis into docs/reports/
```

To run step 3 on Kaggle (2 × T4, about 4 hours), import `notebooks/kaggle_evaluation.ipynb`, attach the repository
and the checkpoints as datasets, and run all cells. See [`docs/EVALUATION_GUIDE.md`](docs/EVALUATION_GUIDE.md) for
both options and the definition of every column.

Model weights are not included (9 drafts of about 1 GB each); step 2 recreates them.

## Testing

```bash
python -m pytest -q
```

The tests run on CPU with tiny random models. They cover:
- the decoding loop: the greedy output is lossless, and sampled tokens follow the target's exact distribution;
- the replay against the real loop;
- the losses and their gradients;
- the data splits, the trainer and the analysis code.

## References

- Leviathan, Kalman and Matias. *Fast Inference from Transformers via Speculative Decoding.* ICML 2023.
- Chen et al. *Accelerating Large Language Model Decoding with Speculative Sampling.* arXiv:2302.01318, 2023.
- Hinton, Vinyals and Dean. *Distilling the Knowledge in a Neural Network.* arXiv:1503.02531, 2015.
- Zhou et al. *DistillSpec: Improving Speculative Decoding via Knowledge Distillation.* ICLR 2024.
- Liu et al. *Online Speculative Decoding.* ICML 2024.
- Cobbe et al. *Training Verifiers to Solve Math Word Problems* (GSM8K). arXiv:2110.14168, 2021.
- Qwen Team. *Qwen2.5 Technical Report.* arXiv:2412.15115, 2024.

## Authors

Jyotsana Sharma, Mahima Mariah and Carlin Joseph. Developed as a course project for Deep Learning at NYU
(Fall 2026).
