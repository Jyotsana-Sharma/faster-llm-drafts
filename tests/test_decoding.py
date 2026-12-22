"""Correctness tests for the decoding and evaluation code, on tiny random models (CPU, float32, about a minute).

Run:  python -m pytest -q tests/test_decoding.py     (or: bash run.sh test)
"""

from __future__ import annotations

import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.acceptance import aggregate, replay_trace, score_references, sweep  # noqa: E402
from src.decoding import (  # noqa: E402
    GREEDY,
    SAMPLE,
    autoregressive_generate,
    batched_generate,
    expected_speedup,
    expected_tokens_per_call,
    make_generator,
    speculative_generate,
    verify_block,
)
from src.models import resolve_dtype, shared_vocab_size  # noqa: E402
from tests.tiny_models import EOS, make_pair, prompts  # noqa: E402

V = 64
MAX_NEW = 40


@pytest.fixture(scope="module")
def pair():
    torch.set_num_threads(2)
    return make_pair(noise=0.35)


def test_shared_vocab_slices_padded_columns(pair):
    target, draft = pair
    assert shared_vocab_size(target, draft) == V


def test_formula_edge_cases():
    assert expected_tokens_per_call(0.0, 4) == 1.0
    assert expected_tokens_per_call(1.0, 4) == 5.0
    assert math.isclose(expected_tokens_per_call(0.5, 1), 1.5)
    assert math.isclose(expected_tokens_per_call(0.8, 4), (1 - 0.8**5) / 0.2)
    assert math.isclose(expected_speedup(0.8, 4, 0.0), expected_tokens_per_call(0.8, 4))


@pytest.mark.parametrize("use_cache", [True, False])
@pytest.mark.parametrize("gamma", [1, 2, 3, 5])
def test_greedy_is_lossless(pair, gamma, use_cache):
    """Greedy speculative decoding returns exactly the target's greedy output."""
    target, draft = pair
    finished = 0
    for p in prompts(8):
        ref = autoregressive_generate(target, p, GREEDY, max_new_tokens=MAX_NEW, eos_token_ids=EOS, vocab_size=V)
        spec = speculative_generate(
            target,
            draft,
            p,
            gamma,
            GREEDY,
            max_new_tokens=MAX_NEW,
            eos_token_ids=EOS,
            use_cache=use_cache,
            vocab_size=V,
        )
        assert spec.tokens == ref.tokens
        assert len(spec.tokens) <= MAX_NEW
        assert spec.finished == ref.finished
        finished += spec.finished
    assert finished > 0, "test prompts should include some end-of-text stops"


def test_cache_and_no_cache_give_same_counts(pair):
    target, draft = pair
    for p in prompts(4, seed=1):
        a = speculative_generate(
            target,
            draft,
            p,
            4,
            GREEDY,
            max_new_tokens=MAX_NEW,
            eos_token_ids=EOS,
            use_cache=True,
            vocab_size=V,
        )
        b = speculative_generate(
            target,
            draft,
            p,
            4,
            GREEDY,
            max_new_tokens=MAX_NEW,
            eos_token_ids=EOS,
            use_cache=False,
            vocab_size=V,
        )
        assert (a.tokens, a.accepted, a.checked, a.proposed, a.target_calls, a.draft_calls) == (
            b.tokens,
            b.accepted,
            b.checked,
            b.proposed,
            b.target_calls,
            b.draft_calls,
        )


def test_counting_identities(pair):
    target, draft = pair
    for p in prompts(6, seed=2):
        r = speculative_generate(
            target,
            draft,
            p,
            4,
            GREEDY,
            max_new_tokens=MAX_NEW,
            eos_token_ids=EOS,
            vocab_size=V,
            record_events=True,
        )
        assert r.accepted <= r.checked <= r.proposed
        assert len(r.rounds) == r.target_calls
        # every round adds its accepted tokens plus one target token, except an accepted final EOS
        assert len(r.tokens) in (r.accepted + r.target_calls, r.accepted + r.target_calls - 1)
        assert all(e["final_token"] == r.tokens[e["pos"]] for e in r.events)


def test_verify_block_sampling_matches_target_distribution():
    """Accept/reject plus residual resampling outputs exactly p (synthetic distributions)."""
    g = torch.Generator().manual_seed(0)
    p = torch.tensor([0.40, 0.25, 0.15, 0.10, 0.06, 0.04])
    q = torch.tensor([0.10, 0.10, 0.40, 0.20, 0.15, 0.05])
    t_logits = torch.log(torch.stack([p, p]))
    counts = Counter()
    trials = 40000
    for _ in range(trials):
        x = int(torch.multinomial(q, 1, generator=g))
        n, nxt, betas = verify_block(t_logits, q[None], [x], SAMPLE, 1.0, g)
        counts[x if n == 1 else nxt] += 1
        assert math.isclose(betas[0], float(torch.minimum(p, q).sum()), rel_tol=1e-5)
    freq = torch.tensor([counts[i] / trials for i in range(6)])
    assert (freq - p).abs().max() < 0.012


def test_sampling_output_distribution_matches_target(pair):
    """End to end: the first and second tokens from speculative sampling follow the target's exact
    distributions (computed in closed form from the target), within sampling noise."""
    target, draft = pair
    p = prompts(1, seed=3)[0]
    with torch.no_grad():
        p1 = torch.softmax(target(input_ids=torch.tensor([p])).logits[0, -1, :V].float(), -1)
        nxt = torch.tensor([p + [a] for a in range(V)])
        p2_given_1 = torch.softmax(target(input_ids=nxt).logits[:, -1, :V].float(), -1)
        p2 = (p1[:, None] * p2_given_1).sum(0)
    runs = 2000
    first, second = Counter(), Counter()
    for i in range(runs):
        s = speculative_generate(
            target,
            draft,
            p,
            3,
            SAMPLE,
            max_new_tokens=2,
            eos_token_ids=(),
            generator=make_generator("cpu", i),
            vocab_size=V,
        )
        first[s.tokens[0]] += 1
        second[s.tokens[1]] += 1
    for counts, exact in ((first, p1), (second, p2)):
        freq = torch.tensor([counts[k] / runs for k in range(V)])
        sd = torch.sqrt(exact * (1 - exact) / runs)
        big = exact > 0.01
        assert ((freq - exact).abs()[big] < 4.5 * sd[big]).all()


def test_sampling_acceptance_matches_sum_min_pq(pair):
    target, draft = pair
    diffs = []
    for i, p in enumerate(prompts(12, seed=4)):
        r = speculative_generate(
            target,
            draft,
            p,
            4,
            SAMPLE,
            max_new_tokens=MAX_NEW,
            eos_token_ids=EOS,
            generator=make_generator("cpu", i),
            vocab_size=V,
            record_events=True,
        )
        diffs += [float(e["accepted"]) - e["beta"] for e in r.events if "beta" in e]
    diffs = np.array(diffs)
    assert abs(diffs.mean()) < 4 * diffs.std() / math.sqrt(len(diffs))


def _refs(target, mode, n, seed):
    out = []
    for i, p in enumerate(prompts(n, seed=seed)):
        gen = make_generator("cpu", 500 + i) if mode == SAMPLE else None
        r = autoregressive_generate(
            target, p, mode, max_new_tokens=MAX_NEW, eos_token_ids=EOS, generator=gen, vocab_size=V
        )
        out.append({"idx": i, "prompt_ids": p, "output_ids": r.tokens, "max_new_tokens": MAX_NEW})
    return out


@pytest.mark.parametrize("gamma", [1, 2, 4, 6])
def test_greedy_replay_equals_real_loop(pair, gamma):
    """The fast replay reproduces every count of the real greedy loop exactly."""
    target, draft = pair
    refs = _refs(target, GREEDY, 8, seed=5)
    recs = score_references(target, draft, refs, GREEDY, batch_size=3, vocab_size=V)
    assert all(rec["target_ok"].all() for rec in recs)
    for ref, rec in zip(refs, recs):
        real = speculative_generate(
            target,
            draft,
            ref["prompt_ids"],
            gamma,
            GREEDY,
            max_new_tokens=MAX_NEW,
            eos_token_ids=EOS,
            vocab_size=V,
        )
        rp = replay_trace(rec, gamma, GREEDY, MAX_NEW, eos_ids=EOS)
        assert real.tokens == ref["output_ids"]
        assert (rp["accepted"], rp["checked"], rp["target_calls"], rp["n_tokens"]) == (
            real.accepted,
            real.checked,
            real.target_calls,
            len(real.tokens),
        )
        assert math.isclose(rp["beta_sum"], real.beta_sum)
        # "proposed" can only be over-counted: the real draft may stop at an end-of-text token it
        # writes after an already-rejected token, which the replay cannot see.
        assert real.proposed <= rp["proposed"] <= real.proposed + gamma * real.target_calls


def test_sampling_replay_matches_real_loop_in_expectation(pair):
    """Given the same outputs, replayed acceptance has the same mean as the real loop's."""
    target, draft = pair
    p = prompts(1, seed=6)[0]
    real_acc = real_chk = 0
    refs = []
    for i in range(150):
        r = speculative_generate(
            target,
            draft,
            p,
            4,
            SAMPLE,
            max_new_tokens=24,
            eos_token_ids=EOS,
            generator=make_generator("cpu", 900 + i),
            vocab_size=V,
        )
        real_acc += r.accepted
        real_chk += r.checked
        refs.append({"idx": i, "prompt_ids": p, "output_ids": r.tokens, "max_new_tokens": 24})
    recs = score_references(target, draft, refs, SAMPLE, batch_size=16, vocab_size=V)
    rows = sweep(recs, [4], SAMPLE, 24, repeats=40, seed=1, eos_ids=EOS)
    real_alpha = real_acc / real_chk
    se = math.sqrt(real_alpha * (1 - real_alpha) / real_chk)
    assert abs(rows[0]["alpha_hat"] - real_alpha) < 4 * se + 0.01, (rows[0]["alpha_hat"], real_alpha)


def test_aggregate_ratios():
    traces = [
        {"n_tokens": 10, "target_calls": 4, "proposed": 12, "checked": 8, "accepted": 6, "beta_sum": 6.0},
        {"n_tokens": 6, "target_calls": 4, "proposed": 12, "checked": 4, "accepted": 2, "beta_sum": 2.0},
    ]
    agg = aggregate(traces)
    assert agg["alpha_hat"] == 8 / 12
    assert agg["tokens_per_call"] == 16 / 8
    assert agg["draft_token_acceptance"] == 8 / 24


def _mixed_length_prompts(n: int, seed: int) -> list[list[int]]:
    g = torch.Generator().manual_seed(seed)
    return [
        torch.randint(3, V, (int(torch.randint(3, 12, (1,), generator=g)),), generator=g).tolist() for _ in range(n)
    ]


def test_batched_greedy_matches_one_at_a_time(pair):
    """Left-padded batched references equal the exact one-prompt loop (float32)."""
    target, _ = pair
    ps = _mixed_length_prompts(9, seed=8)
    batched = batched_generate(
        target, ps, GREEDY, max_new_tokens=MAX_NEW, eos_token_ids=EOS, vocab_size=V, batch_size=4, pad_id=0
    )
    for p, b in zip(ps, batched):
        ref = autoregressive_generate(target, p, GREEDY, max_new_tokens=MAX_NEW, eos_token_ids=EOS, vocab_size=V)
        assert b.tokens == ref.tokens
        assert b.finished == ref.finished


def test_batched_sampling_outputs_are_valid_and_seeded(pair):
    target, _ = pair
    ps = _mixed_length_prompts(6, seed=9)
    a = batched_generate(
        target, ps, SAMPLE, max_new_tokens=MAX_NEW, eos_token_ids=EOS, vocab_size=V, batch_size=4, seed=3
    )
    b = batched_generate(
        target, ps, SAMPLE, max_new_tokens=MAX_NEW, eos_token_ids=EOS, vocab_size=V, batch_size=4, seed=3
    )
    assert [r.tokens for r in a] == [r.tokens for r in b]
    for r in a:
        assert 0 < len(r.tokens) <= MAX_NEW
        assert all(t < V for t in r.tokens)  # padded vocabulary rows are never sampled
        assert r.finished == (r.tokens[-1] in EOS)
        assert not any(t in EOS for t in r.tokens[:-1])


def test_resolve_dtype_on_cpu():
    assert resolve_dtype("auto", "cpu") == "float32"
    assert resolve_dtype("float16", "cpu") == "float16"


def test_find_checkpoints_handles_team_layouts(tmp_path):
    from src.find_checkpoints import find_checkpoints

    layouts = [
        "checkpoints/mask/seed-0/model",
        "checkpoints 2/mask/seed-1/model",
        "upload_tv_seed_2/checkpoints/tv/seed-2/model",
        "kd_seed0",
        "__MACOSX/kd_seed9",
        "copy/checkpoints/mask/seed-0/model",
    ]
    for rel in layouts:
        d = tmp_path / rel
        d.mkdir(parents=True)
        (d / "config.json").write_text("{}")
        (d / "model.safetensors").write_bytes(b"")
    metrics_only = tmp_path / "metrics_only/checkpoints/kd/seed-1"
    metrics_only.mkdir(parents=True)
    (metrics_only / "training_metrics.json").write_text("{}")
    names = [r["name"] for r in find_checkpoints(tmp_path)]
    assert names == ["kd_seed0", "mask_seed0", "mask_seed1", "tv_seed2"]


def test_plain_prompt_matches_training_format():
    from src.prompts import build_messages

    q = "Natalia sold clips to 48 of her friends in April."
    assert build_messages(q, "plain") == [{"role": "user", "content": q}]
    assert build_messages(q, "instruct")[0]["content"].startswith(q)
