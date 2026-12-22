"""Tests for src/failure_analysis.py on small hand-made token logs (CPU, no models)."""

import pandas as pd
import pytest

from src.failure_analysis import _wrap, category, decode_token, greedy_fixed_broken, sampling_by_difficulty


def test_token_decoding_and_categories():
    assert decode_token("\u0120start") == " start"  # 'Ġstart'
    assert decode_token("\u010a\u010a") == "\n\n"  # 'ĊĊ'
    assert decode_token("<|im_end|>") == "<|im_end|>"
    assert category("\u012012") == "numbers"
    assert category("\u0120=") == "operators"
    assert category("\u0120find") == "words"
    assert category("\u010a") == "whitespace"


def _logs(mode, drafts):
    """drafts: {name: list of per-position values}; greedy values are 'rejected', sampling values are sum min(p,q)."""
    rows = []
    for name, values in drafts.items():
        method, _, seed = name.partition("_seed")
        for pos, v in enumerate(values):
            rows.append(
                {
                    "name": name,
                    "method": method,
                    "seed": int(seed) if seed else -1,
                    "mode": mode,
                    "idx": pos // 3,
                    "pos": pos % 3,
                    "token": 100 + pos,
                    "rejected": v if mode == "greedy" else 1 - v,
                    "accept_prob": v if mode == "sample" else 1 - v,
                }
            )
    return pd.DataFrame(rows)


def test_greedy_fixed_and_broken_add_up_to_the_change_in_acceptance():
    untrained = [1, 1, 0, 0, 0, 0]  # rejected at 2 of 6 positions
    trained = [0, 1, 1, 0, 0, 0]  # fixes position 0, breaks position 2
    out = greedy_fixed_broken(_logs("greedy", {"untrained": untrained, "kd_seed0": trained})).iloc[0]
    assert out["fixed_pp"] == pytest.approx(100 / 6)
    assert out["broken_pp"] == pytest.approx(100 / 6)
    assert out["net_pp"] == pytest.approx(0.0)
    assert out["fixed_rate_of_hard"] == pytest.approx(0.5)
    assert out["broken_rate_of_easy"] == pytest.approx(0.25)


def test_sampling_contributions_sum_to_the_net_change():
    untrained = [0.2, 0.6, 0.9, 0.97, 1.0, 1.0]
    trained = [0.5, 0.7, 0.8, 0.95, 0.99, 1.0]
    out = sampling_by_difficulty(_logs("sample", {"untrained": untrained, "mask_seed0": trained}))
    parts = out[out["untrained_accept_prob"] != "all"]["contribution_pp"].sum()
    net = out[out["untrained_accept_prob"] == "all"]["contribution_pp"].item()
    assert parts == pytest.approx(net)
    assert net == pytest.approx(100 * (sum(trained) - sum(untrained)) / 6)


def test_drafts_scored_on_different_answers_are_refused():
    df = _logs("greedy", {"untrained": [0, 1, 0], "kd_seed0": [0, 0, 0]})
    df.loc[df["name"] == "kd_seed0", "token"] += 1
    with pytest.raises(SystemExit):
        greedy_fixed_broken(df)


def test_wrap_breaks_between_tokens_only():
    tokens = ["Let", "'s", " break", " down", " the", " problem"]
    lines = _wrap(tokens, width=12)
    assert ["".join(t for _, t in line) for line in lines] == ["Let's break", "down the", "problem"]
    assert [k for line in lines for k, _ in line] == list(range(len(tokens)))
