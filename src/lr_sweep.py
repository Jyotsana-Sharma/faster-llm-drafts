"""Controlled standard-KD learning-rate selection on GSM8K validation.

Runs 2 full KD trainings at seed 0: 1e-5 vs 3e-5. Changes ONLY LR.
Selects max mean(greedy_proxy, sampling_proxy) on the held-out 500
GSM8K-train validation examples, with lower KL as tie-breaker. These are
teacher-forced diagnostics; real acceptance comes from src/evaluate.py.

Usage:
  python -m src.lr_sweep --run
  python -m src.lr_sweep --select-only
  python -m src.lr_sweep --dry-run
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

CANDIDATES = (1e-5, 3e-5)


def _score(metrics: dict[str, Any]) -> float:
    val = metrics.get("validation")
    if not val or not all(key in val for key in ("greedy_acceptance_proxy", "sampling_acceptance_proxy")):
        raise ValueError("missing validation proxies; rerun with teacher-generated validation data")
    return 0.5 * (val["greedy_acceptance_proxy"] + val["sampling_acceptance_proxy"])


def select_lr(results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Ensure equal experimental budgets, then choose using validation only."""
    if len(results) != 2:
        raise ValueError("expected two candidate LR results")
    if {float(x["learning_rate"]) for x in results} != set(CANDIDATES):
        raise ValueError("results must cover exactly 1e-5 and 3e-5")
    signatures = {
        (
            x["seed"],
            x["method"],
            x["optimizer_steps"],
            x["effective_batch_size"],
            x["train_examples_used"],
            x["validation_examples_used"],
        )
        for x in results
    }
    if len(signatures) != 1 or next(iter(signatures))[1] != "kd":
        raise ValueError("learning-rate comparison has unequal seeds/method/step counts/dataset sizes")
    additional_comparability_keys = (
        "draft_model",
        "target_model",
        "precision",
        "lora",
        "max_length",
        "train_sha256",
        "validation_sha256",
    )
    for key in additional_comparability_keys:
        if len({r.get(key) for r in results}) > 1:
            raise ValueError(f"learning-rate comparison differed in {key}")
    if not all(x.get("valid_full_experiment") for x in results):
        raise ValueError("one candidate used a debug cap or skipped validation")
    if results[0]["train_examples_used"] != 6973 or results[0]["validation_examples_used"] != 500:
        raise ValueError("LR selection requires 6973 train and the full 500 held-out validation examples")
    ordered = sorted(
        results, key=lambda x: (-_score(x), x["validation"]["mean_teacher_student_kl"], x["learning_rate"])
    )
    chosen = ordered[0]
    return {
        "selected_lr": float(chosen["learning_rate"]),
        "selection_seed": 0,
        "criterion": (
            "highest mean of greedy and sampling teacher-forced acceptance proxies; tie break on lower validation KL"
        ),
        "note": "The final kd/mask/tv runs must all reuse this LR, the same data, steps, seeds, and optimizer.",
        "candidates": [{"lr": x["learning_rate"], "score": _score(x), **x["validation"]} for x in ordered],
    }


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--select-only", action="store_true", help="choose from two previously finished training runs")
    mode.add_argument("--dry-run", action="store_true", help="show commands without needing a GPU")
    p.add_argument("--config", type=Path, default=Path("configs/train.json"))
    p.add_argument("--output-root", type=Path, default=Path("checkpoints/lr_sweep"))
    p.add_argument("--selection-path", type=Path, default=Path("configs/selected_lr.json"))
    p.add_argument("--csv-path", type=Path, default=Path("docs/reports/lr_sweep.csv"))
    p.add_argument("--target-model", default=None)
    p.add_argument("--draft-model", default=None)
    p.add_argument("--train-data", type=Path, default=None)
    p.add_argument("--validation-data", type=Path, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--gradient-accumulation", type=int, default=None)
    p.add_argument("--precision", choices=("auto", "bf16", "fp16", "fp32"), default=None)
    p.add_argument("--lora", action="store_true")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    paths = []
    for lr in CANDIDATES:
        root = args.output_root / f"lr_{lr:.0e}"
        cmd = [
            sys.executable,
            "-m",
            "src.train",
            "--config",
            str(args.config),
            "--loss",
            "kd",
            "--seed",
            "0",
            "--learning-rate",
            str(lr),
            "--output-root",
            str(root),
        ]
        for name in (
            "target_model",
            "draft_model",
            "train_data",
            "validation_data",
            "batch_size",
            "gradient_accumulation",
            "precision",
        ):
            value = getattr(args, name)
            if value is not None:
                cmd.extend(["--" + name.replace("_", "-"), str(value)])
        if args.lora:
            cmd.append("--lora")
        print(" ".join(cmd), flush=True)
        if args.run:
            subprocess.run(cmd, check=True)
        paths.append(root / "kd" / "seed-0" / "training_metrics.json")
    if args.dry_run:
        return
    results = []
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"missing full LR result {path}; run the sweep before selecting")
        results.append(json.loads(path.read_text(encoding="utf-8")))
    selected = select_lr(results)
    args.selection_path.parent.mkdir(parents=True, exist_ok=True)
    args.selection_path.write_text(json.dumps(selected, indent=2) + "\n", encoding="utf-8")
    args.csv_path.parent.mkdir(parents=True, exist_ok=True)
    with args.csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "learning_rate",
                "validation_examples",
                "optimizer_steps",
                "greedy_proxy",
                "sampling_proxy",
                "kl",
                "combined_score",
            ],
        )
        writer.writeheader()
        for item in sorted(results, key=lambda x: x["learning_rate"]):
            val = item["validation"]
            writer.writerow(
                {
                    "learning_rate": item["learning_rate"],
                    "validation_examples": item["validation_examples_used"],
                    "optimizer_steps": item["optimizer_steps"],
                    "greedy_proxy": val["greedy_acceptance_proxy"],
                    "sampling_proxy": val["sampling_acceptance_proxy"],
                    "kl": val["mean_teacher_student_kl"],
                    "combined_score": _score(item),
                }
            )
    print(json.dumps(selected, indent=2))


if __name__ == "__main__":
    main()
