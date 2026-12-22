"""Fast, exact acceptance statistics without running the full decoding loop.

Why this works
--------------
Speculative decoding's output has the target's distribution, and a draft token is only judged
if every earlier token in its round was accepted, i.e. matched the output. So the whole
accept/reject trace can be replayed from:
  * the target's output y for a prompt (computed once and shared by every draft), and
  * one teacher-forced forward pass of the target and the draft over prompt + y.

Greedy mode: position t is accepted iff argmax q_t == y_t. The replay is deterministic and
reproduces the real loop exactly (up to floating-point ties).

Sampling mode: given the output token y_t, the draft token at t was accepted with probability
    r_t = min(p_t(y_t), q_t(y_t)) / p_t(y_t),
independently across positions, because P(output y_t and accepted) = min(p_t, q_t)(y_t)
and P(output y_t) = p_t(y_t). Replaying with these probabilities gives the exact distribution of
the trace. `tests/test_decoding.py` checks both modes against the real loop.

This makes the gamma sweep for every checkpoint cost one batched forward pass instead of
hours of decoding. Wall-clock speed still comes from the real loop (`evaluate.py time`).

Exact: accepted, checked, alpha_hat, alpha_analytic, target passes, tokens per target pass.
Approximate: `proposed` (and accepted / proposed). The real draft stops drafting when it writes an
end-of-text token, and after a rejection its later tokens are off the output path, so the replay
assumes a full block of k was drafted. Use `evaluate.py decode` when the exact count matters.
"""

from __future__ import annotations

import numpy as np
import torch

from .decoding import GREEDY, SAMPLE


@torch.inference_mode()
def score_references(
    target,
    draft,
    refs: list[dict],
    mode: str,
    temperature: float = 1.0,
    batch_size: int = 8,
    vocab_size: int | None = None,
    pad_id: int = 0,
) -> list[dict]:
    """Teacher-forced per-position statistics for each reference (prompt_ids, output_ids).

    Returns one dict per reference with numpy arrays over output positions:
      y           output token ids
      match       draft argmax == y           (greedy acceptance indicator)
      target_ok   target argmax == y          (greedy references only: numerical sanity check)
      draft_top   draft argmax token id
      r           min(p(y), q(y)) / p(y)      (sampling: acceptance probability given y)
      beta        exact acceptance probability at the position:
                  greedy: 1[argmax q == argmax p]; sampling: sum_x min(p(x), q(x))
      p_y, q_y    target and draft probability of y (sampling mode)
    """
    V = vocab_size or min(target.get_output_embeddings().weight.shape[0], draft.get_output_embeddings().weight.shape[0])
    out: list[dict] = []
    for start in range(0, len(refs), batch_size):
        batch = refs[start : start + batch_size]
        seqs = [list(r["prompt_ids"]) + list(r["output_ids"]) for r in batch]
        L = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
        mask = torch.zeros((len(seqs), L), dtype=torch.long)
        for b, s in enumerate(seqs):  # right padding keeps real positions unchanged
            ids[b, : len(s)] = torch.tensor(s)
            mask[b, : len(s)] = 1
        t_logits = target(input_ids=ids.to(target.device), attention_mask=mask.to(target.device)).logits
        d_logits = draft(input_ids=ids.to(draft.device), attention_mask=mask.to(draft.device)).logits
        for b, r in enumerate(batch):
            P, n = len(r["prompt_ids"]), len(r["output_ids"])
            if n == 0:
                continue
            tl = t_logits[b, P - 1 : P - 1 + n, :V].float()
            dl = d_logits[b, P - 1 : P - 1 + n, :V].float().to(tl.device)
            y = torch.tensor(r["output_ids"], device=tl.device)
            t_top, d_top = tl.argmax(-1), dl.argmax(-1)
            rec = {
                "y": y.cpu().numpy(),
                "draft_top": d_top.cpu().numpy(),
                "match": (d_top == y).cpu().numpy(),
                "target_ok": (t_top == y).cpu().numpy(),
            }
            if mode == SAMPLE:
                p = torch.softmax(tl / temperature, -1)
                q = torch.softmax(dl / temperature, -1)
                p_y = p.gather(1, y[:, None])[:, 0]
                q_y = q.gather(1, y[:, None])[:, 0]
                rec.update(
                    p_y=p_y.cpu().numpy(),
                    q_y=q_y.cpu().numpy(),
                    r=(torch.minimum(p_y, q_y) / p_y.clamp_min(1e-30)).clamp(0, 1).cpu().numpy(),
                    beta=torch.minimum(p, q).sum(-1).cpu().numpy(),
                )
                del p, q
            else:
                rec["beta"] = (d_top == t_top).float().cpu().numpy()
            out.append({**{k: r[k] for k in r if k not in ("prompt_ids", "output_ids")}, **rec})
        del t_logits, d_logits
    return out


def replay_trace(
    rec: dict,
    gamma: int,
    mode: str,
    max_new_tokens: int,
    rng: np.random.Generator | None = None,
    eos_ids=(),
) -> dict:
    """Replay the speculative-decoding trace for one reference output at draft length gamma.

    Mirrors `speculative_generate`: each round drafts k = min(gamma, max_new - generated - 1)
    tokens, accepts a prefix, then adds one target token (a correction or a bonus). An accepted
    end-of-text token ends generation without a bonus.
    """
    n = len(rec["y"])
    accept = rec["match"] if mode == GREEDY else None
    pos = calls = proposed = checked = accepted = 0
    beta_sum = 0.0
    while pos < n:
        k = min(gamma, max_new_tokens - pos - 1)
        i = 0
        while i < k and pos + i < n:
            ok = bool(accept[pos + i]) if mode == GREEDY else bool(rng.random() < rec["r"][pos + i])
            if not ok:
                break
            i += 1
        calls += 1
        if pos + i == n:  # the final (end-of-text) token was accepted: no bonus
            proposed += i
            checked += i
            accepted += i
            beta_sum += float(np.sum(rec["beta"][pos : pos + i]))
            pos = n
            break
        n_checked = i + 1 if i < k else k
        # The draft stops drafting after it proposes end-of-text. In greedy mode we know the
        # rejected draft token, so the proposed count is exact; in sampling mode it is not known.
        stopped_early = mode == GREEDY and i < k and int(rec["draft_top"][pos + i]) in eos_ids
        proposed += i + 1 if stopped_early else k
        checked += n_checked
        accepted += i
        beta_sum += float(np.sum(rec["beta"][pos : pos + n_checked]))
        pos += i + 1
    return {
        "n_tokens": n,
        "target_calls": calls,
        "proposed": proposed,
        "checked": checked,
        "accepted": accepted,
        "beta_sum": beta_sum,
    }


def aggregate(traces: list[dict]) -> dict:
    """Pool per-prompt traces into the reported numbers (ratios of totals)."""
    tot = {k: float(sum(t[k] for t in traces)) for k in traces[0]}
    tot["alpha_hat"] = tot["accepted"] / tot["checked"] if tot["checked"] else float("nan")
    tot["alpha_analytic"] = tot["beta_sum"] / tot["checked"] if tot["checked"] else float("nan")
    tot["draft_token_acceptance"] = tot["accepted"] / tot["proposed"] if tot["proposed"] else float("nan")
    tot["tokens_per_call"] = tot["n_tokens"] / tot["target_calls"]
    return tot


def sweep(
    records: list[dict],
    gammas: list[int],
    mode: str,
    max_new_tokens: int,
    repeats: int = 20,
    seed: int = 0,
    eos_ids=(),
) -> list[dict]:
    """Aggregated statistics for every gamma. Sampling mode averages `repeats` replays."""
    rows = []
    # Leviathan et al.'s alpha: the mean acceptance probability over every position of the target's
    # outputs (independent of gamma). Used for the formula curve in the Task 1 figure.
    alpha_all = float(np.mean(np.concatenate([r["beta"] for r in records])))
    for g in gammas:
        if mode == GREEDY:
            agg = aggregate([replay_trace(r, g, mode, max_new_tokens, eos_ids=eos_ids) for r in records])
        else:
            rng = np.random.default_rng(seed)
            reps = [
                aggregate([replay_trace(r, g, mode, max_new_tokens, rng, eos_ids) for r in records])
                for _ in range(repeats)
            ]
            agg = {k: float(np.mean([x[k] for x in reps])) for k in reps[0]}
            agg["tokens_per_call_sd"] = float(np.std([x["tokens_per_call"] for x in reps]))
        agg["gamma"] = g
        agg["alpha_all_positions"] = alpha_all
        rows.append(agg)
    return rows
