# Results

| Path | Contents | Produced by |
| --- | --- | --- |
| `training/<method>/seed-<k>/` | `training_config.json`, `training_metrics.json` (validation acceptance proxies, wall time), `training_history.jsonl` (loss per step) for all 9 runs | `scripts/train.sh train-all` (A100, about 15 min per run) |
| `training/logs/` | console logs of the Method A (mask) and Method B (tv) runs | `scripts/train.sh` |
| `scores.csv` | acceptance rate and tokens per target pass for every draft, mode and draft length γ (replayed, 300 test prompts) | `bash run.sh score-all` or the Kaggle notebook |
| `decode.csv` | real speculative-decoding loop on the untrained draft (Task 1), with lossless and replay checks | `bash run.sh baseline` |
| `timing.csv` | wall-clock speedups and the draft/target cost ratio | `bash run.sh time` |
| `check_report.json` | correctness checks (float32) | `bash run.sh check` |

`references/` (the target's answers to the test prompts) and `token_logs/` (one line per answer token, 1.4 million
positions over the 10 drafts) are reproducible and large, so they are not committed. The failure analysis built from
the token logs is committed in `docs/reports/failure_analysis/` (`bash run.sh failure-analysis` rebuilds it).

The evaluation ran on Kaggle (2 × Tesla T4, float16): Qwen2.5-3B-Instruct target, the training prompt
format and the 300-question test split, max 256 new tokens.

Model weights are not in the repository (9 drafts × about 1 GB). Rebuild them with `scripts/train.sh train-all`.
