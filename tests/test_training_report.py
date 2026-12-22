import json

import pytest

from src.training_report import build_baseline_comparison, build_training_table


def _record(root, method, seed, lr=1e-5):
    path = root / method / f"seed-{seed}" / "training_metrics.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "valid_full_experiment": True,
                "learning_rate": lr,
                "seed": seed,
                "optimizer_steps": 400,
                "effective_batch_size": 32,
                "train_examples_used": 6973,
                "validation_examples_used": 500,
                "epochs_completed": 2,
                "draft_model": "draft",
                "target_model": "target",
                "precision": "bf16",
                "lora": False,
                "max_length": 1024,
                "train_sha256": "train-hash",
                "validation_sha256": "val-hash",
                "validation": {
                    "greedy_acceptance_proxy": 0.5 + 0.01 * seed,
                    "sampling_acceptance_proxy": 0.6 + 0.01 * seed,
                    "mean_teacher_student_kl": 0.2,
                },
                "wall_seconds": 10.0,
            }
        )
    )


def test_report_only_uses_existing_runs(tmp_path):
    _record(tmp_path, "kd", 0)
    runs, summary = build_training_table(tmp_path)
    assert len(runs) == 1
    assert len(summary) == 1
    assert summary[0]["n_seeds"] == 1
    assert summary[0]["greedy_acceptance_proxy_std"] is None


def test_report_rejects_different_budgets(tmp_path):
    _record(tmp_path, "kd", 0, lr=1e-5)
    _record(tmp_path, "kd", 1, lr=3e-5)
    with pytest.raises(ValueError, match="inconsistent budgets"):
        build_training_table(tmp_path)


def test_report_rejects_different_methods_with_unequal_budgets(tmp_path):
    _record(tmp_path, "kd", 0, lr=1e-5)
    _record(tmp_path, "tv", 0, lr=3e-5)
    with pytest.raises(ValueError, match="different methods used unequal"):
        build_training_table(tmp_path)


def test_report_rejects_different_dataset_hashes(tmp_path):
    _record(tmp_path, "kd", 0)
    _record(tmp_path, "mask", 0)
    path = tmp_path / "mask" / "seed-0" / "training_metrics.json"
    item = json.loads(path.read_text())
    item["train_sha256"] = "different"
    path.write_text(json.dumps(item))
    with pytest.raises(ValueError, match="different methods used unequal"):
        build_training_table(tmp_path)


def test_baseline_comparison_is_delta_not_claimed_acceptance(tmp_path):
    _record(tmp_path, "kd", 0)
    _record(tmp_path, "mask", 0)
    _, summary = build_training_table(tmp_path)
    comparison = build_baseline_comparison(summary)
    mask = next(row for row in comparison if row["method"] == "mask")
    assert mask["greedy_proxy_delta_vs_kd"] == pytest.approx(0.0)
    assert "not_speculative_decoding" in mask["metric_scope"]
