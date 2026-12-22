"""Summarize the real training metrics of every run; never interpolate missing GPU runs.

python -m src.training_report --checkpoint-root checkpoints --output-dir docs/reports
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path
from typing import Any


def build_training_table(root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    individual: list[dict[str, Any]] = []
    summary: list[dict[str, Any]] = []
    across_methods: set[tuple[Any, ...]] = set()
    for method in ("kd", "mask", "tv"):
        entries = []
        for seed in (0, 1, 2):
            path = root / method / f"seed-{seed}" / "training_metrics.json"
            if not path.is_file():
                continue
            item = json.loads(path.read_text(encoding="utf-8"))
            if not item.get("valid_full_experiment"):
                raise ValueError(f"debug run cannot be reported as full experiment: {path}")
            v = item.get("validation")
            if not v:
                raise ValueError(f"run has no validation proxies: {path}")
            entries.append(item)
            individual.append(
                {
                    "method": method,
                    "seed": seed,
                    "learning_rate": item["learning_rate"],
                    "optimizer_steps": item["optimizer_steps"],
                    "greedy_proxy": v["greedy_acceptance_proxy"],
                    "sampling_proxy": v["sampling_acceptance_proxy"],
                    "validation_kl": v["mean_teacher_student_kl"],
                    "wall_seconds": item["wall_seconds"],
                }
            )
        if not entries:
            continue
        # Never aggregate non-comparable training budgets as a fair method result.
        budgets = {
            (
                x["learning_rate"],
                x["optimizer_steps"],
                x["effective_batch_size"],
                x["train_examples_used"],
                x["validation_examples_used"],
                x.get("epochs_completed"),
                x.get("draft_model"),
                x.get("target_model"),
                x.get("precision"),
                x.get("lora"),
                x.get("max_length"),
                x.get("train_sha256"),
                x.get("validation_sha256"),
            )
            for x in entries
        }
        if len(budgets) != 1:
            raise ValueError(f"inconsistent budgets within {method} seeds")
        across_methods.update(budgets)
        proxies = [x["validation"] for x in entries]
        row: dict[str, Any] = {
            "method": method,
            "n_seeds": len(entries),
            "seeds": ",".join(str(x["seed"]) for x in entries),
            "learning_rate": entries[0]["learning_rate"],
        }
        for field in ("greedy_acceptance_proxy", "sampling_acceptance_proxy", "mean_teacher_student_kl"):
            vals = [float(x[field]) for x in proxies]
            row[field + "_mean"] = statistics.mean(vals)
            row[field + "_std"] = statistics.stdev(vals) if len(vals) > 1 else None
        summary.append(row)
    if len(across_methods) > 1:
        raise ValueError(
            "different methods used unequal learning rates/steps/data sizes/batches; cannot fairly compare"
        )
    return individual, summary


def build_baseline_comparison(summary: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compute transparent proxy deltas relative to standard KD.

    These remain teacher-forced validation diagnostics. They are not actual
    speculative-decoding acceptance rates, which come from src/evaluate.py.
    """
    by_method = {row["method"]: row for row in summary}
    baseline = by_method.get("kd")
    if baseline is None:
        raise ValueError("KD baseline is missing; cannot compute method deltas")
    output = []
    for method in ("kd", "mask", "tv"):
        row = by_method.get(method)
        if row is None:
            continue
        output.append(
            {
                "method": method,
                "n_seeds": row["n_seeds"],
                "greedy_proxy_mean": row["greedy_acceptance_proxy_mean"],
                "greedy_proxy_delta_vs_kd": row["greedy_acceptance_proxy_mean"]
                - baseline["greedy_acceptance_proxy_mean"],
                "sampling_proxy_mean": row["sampling_acceptance_proxy_mean"],
                "sampling_proxy_delta_vs_kd": row["sampling_acceptance_proxy_mean"]
                - baseline["sampling_acceptance_proxy_mean"],
                "validation_kl_mean": row["mean_teacher_student_kl_mean"],
                "validation_kl_delta_vs_kd": row["mean_teacher_student_kl_mean"]
                - baseline["mean_teacher_student_kl_mean"],
                "metric_scope": "teacher_forced_validation_proxy_not_speculative_decoding",
            }
        )
    return output


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint-root", type=Path, default=Path("checkpoints"))
    p.add_argument("--output-dir", type=Path, default=Path("docs/reports"))
    p.add_argument("--require-complete", action="store_true", help="fail unless kd/mask/tv each contain seeds 0,1,2")
    args = p.parse_args()
    individual, summary = build_training_table(args.checkpoint_root)
    if not individual:
        print("No real trained checkpoints found. Nothing reported. Synthetic plots in docs/reports are NOT results.")
        return
    if args.require_complete:
        observed = {(row["method"], row["seed"]) for row in individual}
        expected = {(method, seed) for method in ("kd", "mask", "tv") for seed in (0, 1, 2)}
        if observed != expected:
            missing = sorted(expected - observed)
            raise ValueError(f"incomplete 3-method x 3-seed experiment; missing {missing}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(args.output_dir / "training_runs.csv", individual)
    _write_csv(args.output_dir / "training_summary.csv", summary)
    comparison = build_baseline_comparison(summary)
    _write_csv(args.output_dir / "proxy_comparison_vs_kd.csv", comparison)
    print(json.dumps({"individual": individual, "summary": summary, "comparison": comparison}, indent=2))
    print("Teacher-forced acceptance proxies only: measure real acceptance and speedup with src/evaluate.py.")


if __name__ == "__main__":
    main()
