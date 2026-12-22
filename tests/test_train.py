"""Trainer tests: teacher-forced acceptance, LR protocol, config, smoke modes."""

import json

import pytest
import torch

from src.lr_sweep import select_lr
from src.train import _parse_args, acceptance_proxy_counts, aggregate_proxy_counts, synthetic_smoke_test


def test_proxy_matches_manual_greedy_and_sampling_tv():
    # Only the first logit is used: second token is the first answer token.
    t = torch.tensor([[[0.6, 0.3, 0.1], [0.0, 0.0, 0.0]]]).log()
    d = torch.tensor([[[0.2, 0.5, 0.3], [0.0, 0.0, 0.0]]]).log()
    mask = torch.tensor([[False, True]])
    counters = acceptance_proxy_counts(t, d, mask)
    assert counters["tokens"] == 1
    assert counters["greedy_matches"] == 0
    assert counters["sampling_overlap_sum"] == pytest.approx(0.6, abs=1e-6)
    aggregated = aggregate_proxy_counts([counters, counters])
    assert aggregated["sampling_acceptance_proxy"] == pytest.approx(0.6, abs=1e-6)
    assert aggregated["greedy_acceptance_proxy"] == 0
    assert aggregated["mean_teacher_student_kl"] > 0


def test_proxy_ignores_prompt_and_padding_logits():
    t = torch.randn(1, 5, 3)
    d = t.clone()
    mask = torch.tensor([[False, False, True, False, False]])
    baseline = acceptance_proxy_counts(t, d, mask)
    d[:, 0] += 5000
    d[:, 3] -= 5000
    d[:, 4] += 5000
    assert acceptance_proxy_counts(t, d, mask) == baseline
    assert baseline["greedy_matches"] == 1
    assert baseline["sampling_overlap_sum"] == pytest.approx(1.0, abs=1e-5)


def test_proxy_raises_on_no_valid_tokens():
    with pytest.raises(ValueError, match="no valid answer tokens"):
        aggregate_proxy_counts([acceptance_proxy_counts(torch.zeros(1, 2, 4), torch.zeros(1, 2, 4), torch.zeros(1, 2))])


def lr_metrics(lr, score, kl=0.1, steps=400, cap=False):
    return {
        "learning_rate": lr,
        "method": "kd",
        "seed": 0,
        "optimizer_steps": steps,
        "effective_batch_size": 32,
        "train_examples_used": 6973,
        "validation_examples_used": 500,
        "valid_full_experiment": not cap,
        "validation": {
            "greedy_acceptance_proxy": score,
            "sampling_acceptance_proxy": score,
            "mean_teacher_student_kl": kl,
        },
    }


def test_lr_sweep_selects_best_validation_and_records_both():
    result = select_lr([lr_metrics(1e-5, 0.7), lr_metrics(3e-5, 0.75)])
    assert result["selected_lr"] == 3e-5
    assert len(result["candidates"]) == 2
    assert "teacher-forced" in result["criterion"]


def test_lr_sweep_tiebreak_lower_kl():
    assert select_lr([lr_metrics(1e-5, 0.7, 0.2), lr_metrics(3e-5, 0.7, 0.1)])["selected_lr"] == 3e-5


@pytest.mark.parametrize("broken", [lr_metrics(3e-5, 0.8, steps=1), lr_metrics(3e-5, 0.8, cap=True)])
def test_lr_sweep_rejects_unfair_comparison(broken):
    with pytest.raises(ValueError):
        select_lr([lr_metrics(1e-5, 0.7), broken])


def test_config_reads_file_and_cli_overrides(tmp_path):
    c = tmp_path / "train.json"
    c.write_text(json.dumps({"learning_rate": 3e-5, "batch_size": 4, "gradient_accumulation": 8}))
    args = _parse_args(["--config", str(c), "--learning-rate", "1e-5", "--loss", "mask"])
    assert args.learning_rate == 1e-5
    assert args.batch_size * args.gradient_accumulation == 32
    assert args.loss == "mask"


@pytest.mark.parametrize("method", ["kd", "mask", "tv"])
def test_synthetic_smoke_all_losses(method):
    assert synthetic_smoke_test(method, seed=0, steps=30) >= -1e-5


def test_lr_sweep_rejects_incomplete_subset_even_if_budgets_match():
    a, b = lr_metrics(1e-5, 0.7), lr_metrics(3e-5, 0.8)
    a["train_examples_used"] = b["train_examples_used"] = 500
    with pytest.raises(ValueError, match="6973 train"):
        select_lr([a, b])
