# Distillation losses

All three training methods minimise a weighted forward KL between the frozen target and the draft, computed on
the target's own answers with teacher forcing. They are implemented in `src/losses.py` (`loss_fn`) and selected
with `python -m src.train --loss kd|mask|tv`.

## Definitions

At every answer position $t \in A$ of a micro-batch, let $p_t$ be the target's next-token distribution and $q_t$
the draft's. Prompt and padding positions are excluded, and the logits at position $t$ are paired with the answer
mask at $t+1$ (a causal model's logit at $t$ predicts token $t+1$).

| Method | `--loss` | Raw weight $\tilde w_t$ |
| --- | --- | --- |
| Standard distillation | `kd` | 1 |
| Method A: hard mask | `mask` | 1 where $\arg\max p_t \ne \arg\max q_t$ (the positions greedy decoding rejects), 0.1 elsewhere |
| Method B: soft weights | `tv` | $\mathrm{TV}(p_t, q_t) = \tfrac12 \sum_x \lvert p_t(x) - q_t(x) \rvert$ |

The loss is

$$
L = \frac{1}{|A|} \sum_{t \in A} w_t \, \mathrm{KL}(p_t \,\|\, q_t),
\qquad
w_t = \frac{\tilde w_t}{\frac{1}{|A|}\sum_{j \in A} \tilde w_j}.
$$

- The weights are recomputed from the current draft for every micro-batch and detached: no gradient flows
  through them.
- Normalising them to average 1 keeps the loss scale, and so the effective learning rate, equal across methods.
- If every TV weight is zero (identical distributions), uniform weights are used instead of dividing by zero.
- Probabilities are computed in float32 at the selected answer positions.

## Why TV

In speculative sampling the draft token at a position is accepted with probability
$\sum_x \min(p(x), q(x)) = 1 - \mathrm{TV}(p, q)$, so Method B weights each position by exactly its sampling
rejection probability. Method A targets greedy decoding, which rejects exactly where the top tokens differ.
This motivates the weighting; it does not guarantee a speedup, and in our experiments standard distillation won
(see the README).

## Equal training budget

The nine runs differ only in `--loss` and `--seed`. Everything else is fixed by `configs/train.json`,
`configs/selected_lr.json` and `configs/runs/*.json` (checked by `tests/test_training_configs.py`):

- the same 6,973 training answers (SHA-256 recorded in each run's `training_metrics.json`);
- AdamW at a constant learning rate of 1e-5, chosen on standard distillation by `scripts/train.sh lr-sweep`;
- 2 epochs, 436 optimizer steps of 32 sequences (micro-batch 4, gradient accumulation 8);
- bf16 full fine-tuning of Qwen2.5-0.5B-Instruct, with Qwen2.5-3B-Instruct as the frozen target;
- seeds 0, 1 and 2.

## Checking the losses on CPU

```bash
python -m pytest -q tests/test_losses.py tests/test_training_configs.py
python -m src.train --loss kd   --seed 0 --smoke-test     # synthetic optimization, no downloads
python -m src.train --loss mask --seed 0 --smoke-test
python -m src.train --loss tv   --seed 0 --smoke-test
```

`notebooks/loss_validation.ipynb` walks through the same maths: raw and normalised weights, gradient checks and
a small optimization example.
