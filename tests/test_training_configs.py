import json
from pathlib import Path

import pytest

from src.train import _parse_args

EXPECTED_SHARED = {
    "draft_model": "Qwen/Qwen2.5-0.5B-Instruct",
    "target_model": "Qwen/Qwen2.5-3B-Instruct",
    "train_data": "data/generated/train.jsonl",
    "validation_data": "data/generated/val.jsonl",
    "epochs": 2,
    "learning_rate": 1e-5,
    "weight_decay": 0.01,
    "batch_size": 4,
    "gradient_accumulation": 8,
    "max_length": 1024,
    "precision": "auto",
    "gradient_checkpointing": True,
    "lora": False,
}


@pytest.mark.parametrize("method", ["mask", "tv"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_six_run_configs_only_vary_method_and_seed(method, seed):
    path = Path(f"configs/runs/{method}_seed_{seed}.json")
    config = json.loads(path.read_text())
    assert config["loss"] == method
    assert config["seed"] == seed
    for key, value in EXPECTED_SHARED.items():
        assert config[key] == value
    assert config["batch_size"] * config["gradient_accumulation"] == 32

    parsed = _parse_args(["--config", str(path), "--show-config"])
    assert parsed.loss == method
    assert parsed.seed == seed
    assert parsed.learning_rate == 1e-5
    assert parsed.epochs == 2
    assert parsed.batch_size * parsed.gradient_accumulation == 32


def test_runs_shared_budget_matches_kd_config():
    baseline = json.loads(Path("configs/train.json").read_text())
    for path in sorted(Path("configs/runs").glob("*.json")):
        candidate = json.loads(path.read_text())
        for key, expected in EXPECTED_SHARED.items():
            assert baseline[key] == expected
            assert candidate[key] == baseline[key]
