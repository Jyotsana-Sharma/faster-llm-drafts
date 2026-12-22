"""Speculative decoding (Leviathan et al., 2023; Chen et al., 2023) for Hugging Face causal LMs.

Public API:
    speculative_generate(target, draft, prompt_ids, gamma, mode)  -> DecodeResult
    autoregressive_generate(model, prompt_ids, mode)              -> DecodeResult (one model alone)
    verify_block(target_logits, draft_logits, draft_tokens, mode) -> (n_accepted, next_token, betas)

Batch size is 1 (the setting the speedup is measured in). Logits are sliced to the vocabulary
columns both models share, so a padded embedding matrix in either model does not matter.

Counting conventions (used everywhere in the evaluation):
    proposed  draft tokens the draft wrote
    checked   draft tokens the target actually judged: every accepted token plus the first
              rejected token of each round. Tokens after a rejection are never judged.
    accepted  draft tokens the target kept
    alpha_hat = accepted / checked   per-token acceptance probability (what the formula needs)
    accepted / proposed              fraction of drafted tokens kept (depends on gamma)
    tokens_per_call = generated tokens / target forward passes
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch

GREEDY, SAMPLE = "greedy", "sample"
MODES = (GREEDY, SAMPLE)


@dataclass
class DecodeResult:
    tokens: list[int] = field(default_factory=list)  # generated token ids (prompt excluded)
    target_calls: int = 0  # target forward passes
    draft_calls: int = 0  # draft forward passes
    proposed: int = 0
    checked: int = 0
    accepted: int = 0
    beta_sum: float = 0.0  # sum over checked positions of the exact acceptance probability
    rounds: list[int] = field(default_factory=list)  # accepted tokens per round
    finished: bool = False  # stopped on an end-of-text token
    seconds: float = 0.0
    events: list[dict] | None = None  # per-position log, when requested

    @property
    def alpha_hat(self) -> float:
        return self.accepted / self.checked if self.checked else float("nan")

    @property
    def alpha_analytic(self) -> float:
        return self.beta_sum / self.checked if self.checked else float("nan")

    @property
    def tokens_per_call(self) -> float:
        return len(self.tokens) / self.target_calls if self.target_calls else float("nan")

    def summary(self) -> dict:
        return {
            "n_tokens": len(self.tokens),
            "target_calls": self.target_calls,
            "draft_calls": self.draft_calls,
            "proposed": self.proposed,
            "checked": self.checked,
            "accepted": self.accepted,
            "beta_sum": self.beta_sum,
            "finished": self.finished,
            "seconds": self.seconds,
        }


def expected_tokens_per_call(alpha: float, gamma: int) -> float:
    """Leviathan et al. (2023), Eq. 1: E[tokens per target pass] = (1 - a^(g+1)) / (1 - a)."""
    if alpha >= 1.0:
        return float(gamma + 1)
    return (1.0 - alpha ** (gamma + 1)) / (1.0 - alpha)


def expected_speedup(alpha: float, gamma: int, cost_ratio: float) -> float:
    """Leviathan et al. (2023), Theorem 3.8: walltime improvement with draft/target cost ratio c."""
    return expected_tokens_per_call(alpha, gamma) / (gamma * cost_ratio + 1.0)


# ----------------------------------------------------------------------------- helpers


def _sync(device) -> None:
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def _probs(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    return torch.softmax(logits.float() / temperature, dim=-1)


def _forward(model, tokens: list[int], cache, vocab: int):
    """Run `tokens` through the model on top of `cache`; return (logits[len(tokens), vocab], cache)."""
    ids = torch.tensor([tokens], device=model.device)
    out = model(input_ids=ids, past_key_values=cache, use_cache=cache is not False)
    return out.logits[0, :, :vocab], out.past_key_values


def _forward_full(model, tokens: list[int], vocab: int) -> torch.Tensor:
    """No-cache forward over the whole sequence (version 1 of the loop)."""
    ids = torch.tensor([tokens], device=model.device)
    return model(input_ids=ids, use_cache=False).logits[0, :, :vocab]


def _crop(cache, length: int):
    """Drop cached keys/values beyond `length` tokens (after a rejection)."""
    if cache is None:
        return None
    if hasattr(cache, "crop"):
        cache.crop(length)
        return cache
    return tuple((k[..., :length, :], v[..., :length, :]) for k, v in cache)  # legacy tuples


def _pick(logits_row: torch.Tensor, mode: str, temperature: float, generator) -> tuple[int, torch.Tensor | None]:
    """Choose the next token from one row of logits. Returns (token, probs or None)."""
    if mode == GREEDY:
        return int(logits_row.argmax()), None
    probs = _probs(logits_row, temperature)
    return int(torch.multinomial(probs, 1, generator=generator)), probs


def make_generator(device, seed: int | None):
    if seed is None:
        return None
    return torch.Generator(device=torch.device(device)).manual_seed(int(seed))


# ----------------------------------------------------------------------------- verification


def verify_block(
    target_logits: torch.Tensor,
    draft_probs: torch.Tensor | None,
    draft_tokens: list[int],
    mode: str,
    temperature: float = 1.0,
    generator=None,
) -> tuple[int, int, list[float]]:
    """Judge one block of draft tokens.

    target_logits: [k + 1, V] target logits at the positions that predict each draft token,
                   plus one more row for the bonus token.
    draft_probs:   [k, V] draft probabilities used to sample the draft tokens (sampling mode only).
    Returns (n_accepted, next_token, betas), where next_token is the target's correction for the
    first rejected token, or the bonus token when all k were accepted, and betas holds the exact
    acceptance probability at every checked position.
    """
    k = len(draft_tokens)
    if mode == GREEDY:
        top = target_logits.argmax(dim=-1).tolist()
        n = 0
        while n < k and top[n] == draft_tokens[n]:
            n += 1
        betas = [1.0] * n + ([0.0] if n < k else [])
        return n, top[n], betas

    p = _probs(target_logits, temperature)
    betas: list[float] = []
    for i, x in enumerate(draft_tokens):
        q = draft_probs[i]
        betas.append(float(torch.minimum(p[i], q).sum()))
        u = torch.rand((), generator=generator, device=p.device)
        if u * q[x] < p[i, x]:  # accept with probability min(1, p/q)
            continue
        residual = (p[i] - q).clamp_min(0.0)
        total = residual.sum()
        residual = residual / total if total > 0 else p[i]
        return i, int(torch.multinomial(residual, 1, generator=generator)), betas
    return k, int(torch.multinomial(p[k], 1, generator=generator)), betas


# ----------------------------------------------------------------------------- decoding loops


@torch.inference_mode()
def speculative_generate(
    target,
    draft,
    prompt_ids: list[int],
    gamma: int = 4,
    mode: str = GREEDY,
    temperature: float = 1.0,
    max_new_tokens: int = 256,
    eos_token_ids=(),
    use_cache: bool = True,
    generator=None,
    vocab_size: int | None = None,
    record_events: bool = False,
) -> DecodeResult:
    """Generate up to `max_new_tokens` tokens with speculative decoding.

    Greedy mode returns exactly the target's greedy output. Sampling mode returns a sample
    from the target's distribution at `temperature` (both models use the same temperature).
    """
    assert mode in MODES, mode
    assert gamma >= 0
    V = vocab_size or min(target.get_output_embeddings().weight.shape[0], draft.get_output_embeddings().weight.shape[0])
    eos = set(int(e) for e in eos_token_ids)
    seq = list(prompt_ids)
    P = len(seq)
    res = DecodeResult(events=[] if record_events else None)
    t_cache = d_cache = None
    t_len = d_len = 0  # tokens whose keys/values sit in each cache

    _sync(target.device)
    start = time.perf_counter()
    while len(seq) - P < max_new_tokens:
        remaining = max_new_tokens - (len(seq) - P)
        k = min(gamma, remaining - 1)  # never draft tokens that could not be kept

        # 1. Draft proposes up to k tokens.
        proposals: list[int] = []
        draft_rows: list[torch.Tensor] = []
        for _ in range(k):
            ctx = seq + proposals
            if use_cache:
                logits, d_cache = _forward(draft, ctx[d_len:], d_cache, V)
                d_len = len(ctx)
                row = logits[-1]
            else:
                row = _forward_full(draft, ctx, V)[-1]
            res.draft_calls += 1
            tok, probs = _pick(row, mode, temperature, generator)
            proposals.append(tok)
            if probs is not None:
                draft_rows.append(probs)
            if tok in eos:
                break
        k_eff = len(proposals)

        # 2. Target scores the prompt-so-far plus all proposals in one pass.
        block = seq + proposals
        if use_cache:
            logits, t_cache = _forward(target, block[t_len:], t_cache, V)
            offset = len(seq) - 1 - t_len
            t_rows = logits[offset : offset + k_eff + 1]
        else:
            t_rows = _forward_full(target, block, V)[len(seq) - 1 : len(seq) + k_eff]
        res.target_calls += 1

        # 3. Accept a prefix of the proposals, then add the target's own token.
        d_probs = torch.stack(draft_rows) if draft_rows else None
        n, nxt, betas = verify_block(t_rows, d_probs, proposals, mode, temperature, generator)
        emitted = proposals[:n]
        if emitted and emitted[-1] in eos:  # an accepted end-of-text token ends generation
            res.finished = True
        else:
            emitted.append(nxt)
            res.finished = nxt in eos

        n_checked = min(n + 1, k_eff)
        res.proposed += k_eff
        res.accepted += n
        res.checked += n_checked
        res.beta_sum += sum(betas)
        res.rounds.append(n)
        if res.events is not None:
            pos0 = len(seq) - P
            for i in range(n_checked):
                res.events.append(
                    {
                        "pos": pos0 + i,
                        "draft_token": proposals[i],
                        "accepted": i < n,
                        "final_token": emitted[i],
                        "beta": betas[i],
                    }
                )
            if n == k_eff and len(emitted) > n:
                res.events.append({"pos": pos0 + n, "final_token": emitted[n], "bonus": True})

        seq.extend(emitted)
        if res.finished:
            break
        # Keep only keys/values of confirmed tokens; the last token is fed again next round.
        if use_cache:
            t_len = len(seq) - 1
            t_cache = _crop(t_cache, t_len)
            if d_len > len(seq) - 1:
                d_len = len(seq) - 1
                d_cache = _crop(d_cache, d_len)

    _sync(target.device)
    res.seconds = time.perf_counter() - start
    res.tokens = seq[P:]
    return res


@torch.inference_mode()
def autoregressive_generate(
    model,
    prompt_ids: list[int],
    mode: str = GREEDY,
    temperature: float = 1.0,
    max_new_tokens: int = 256,
    eos_token_ids=(),
    generator=None,
    vocab_size: int | None = None,
) -> DecodeResult:
    """One model alone, one token per forward pass, with a KV cache.

    Uses raw logits (no repetition penalty, top-k or top-p), so it is the exact reference
    that speculative decoding must match. Hugging Face `generate` would apply Qwen's
    generation_config defaults unless they are overridden.
    """
    V = vocab_size or model.get_output_embeddings().weight.shape[0]
    eos = set(int(e) for e in eos_token_ids)
    res = DecodeResult()
    _sync(model.device)
    start = time.perf_counter()
    logits, cache = _forward(model, list(prompt_ids), None, V)
    res.target_calls += 1
    out: list[int] = []
    while True:
        tok, _ = _pick(logits[-1], mode, temperature, generator)
        out.append(tok)
        if tok in eos:
            res.finished = True
            break
        if len(out) >= max_new_tokens:
            break
        logits, cache = _forward(model, [tok], cache, V)
        res.target_calls += 1
    _sync(model.device)
    res.seconds = time.perf_counter() - start
    res.tokens = out
    return res


@torch.inference_mode()
def batched_generate(
    model,
    prompts: list[list[int]],
    mode: str = GREEDY,
    temperature: float = 1.0,
    max_new_tokens: int = 256,
    eos_token_ids=(),
    vocab_size: int | None = None,
    batch_size: int = 16,
    seed: int = 0,
    pad_id: int = 0,
    progress=None,
) -> list[DecodeResult]:
    """One model alone, many prompts at once (Hugging Face `generate`, left padding).

    Much faster than `autoregressive_generate` for making reference outputs, because a GPU runs
    16 sequences in about the time of one. Plain greedy or plain sampling at `temperature`:
    no repetition penalty, top-k or top-p, and only the first `vocab_size` token ids can be chosen.
    The model's own generation_config is swapped for a neutral one during the call, so Qwen's
    sampling defaults can never leak in. Batching can flip a token where the model is almost exactly
    undecided between two (a floating-point tie); `evaluate.py references --verify` reports how
    often greedy outputs differ from the one-at-a-time loop.
    """
    from transformers import GenerationConfig, LogitsProcessor, LogitsProcessorList

    V = vocab_size or model.get_output_embeddings().weight.shape[0]

    class OnlyRealTokens(LogitsProcessor):
        def __call__(self, input_ids, scores):
            scores[:, V:] = -float("inf")
            return scores

    eos = [int(e) for e in eos_token_ids]
    sample = mode == SAMPLE
    cfg = GenerationConfig(
        max_new_tokens=max_new_tokens,
        do_sample=sample,
        temperature=temperature if sample else None,
        top_k=0 if sample else None,
        top_p=1.0 if sample else None,
        repetition_penalty=1.0,
        num_beams=1,
        eos_token_id=eos or None,
        pad_token_id=pad_id,
    )
    saved_cfg = model.generation_config
    model.generation_config = GenerationConfig(eos_token_id=eos or None, pad_token_id=pad_id)
    results: list[DecodeResult] = [None] * len(prompts)
    # Sort by length so each batch needs little padding; restore the original order at the end.
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    try:
        for b, start in enumerate(range(0, len(order), batch_size)):
            idx = order[start : start + batch_size]
            L = max(len(prompts[i]) for i in idx)
            ids = torch.full((len(idx), L), pad_id, dtype=torch.long)
            mask = torch.zeros((len(idx), L), dtype=torch.long)
            for r, i in enumerate(idx):
                ids[r, L - len(prompts[i]) :] = torch.tensor(prompts[i])
                mask[r, L - len(prompts[i]) :] = 1
            if sample:
                torch.manual_seed(seed + b)
            _sync(model.device)
            t0 = time.perf_counter()
            out = model.generate(
                input_ids=ids.to(model.device),
                attention_mask=mask.to(model.device),
                generation_config=cfg,
                logits_processor=LogitsProcessorList([OnlyRealTokens()]),
            )
            _sync(model.device)
            secs = (time.perf_counter() - t0) / len(idx)
            for r, i in enumerate(idx):
                toks = out[r, L:].tolist()
                res = DecodeResult(seconds=secs)
                for t in toks:
                    res.tokens.append(t)
                    if t in eos:
                        res.finished = True
                        break
                res.target_calls = len(res.tokens)
                results[i] = res
            if progress:
                progress(min(start + batch_size, len(order)), len(order))
    finally:
        model.generation_config = saved_cfg
    return results
