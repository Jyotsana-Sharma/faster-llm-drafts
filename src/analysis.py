"""Aggregate speculative-decoding logs and create research figures.

This module defines a flat, auditable JSONL schema for per-proposal decoding
logs (the evaluation's own per-position token logs are analysed by
src/failure_analysis.py, which reuses ``token_category`` from here).
Each row represents one draft proposal token:

``run_id, method, seed, mode, gamma, phase, prompt_id, pass_id,
proposal_index, token_text, status, emitted_tokens, pass_latency_ms,
baseline_latency_ms``.

``status`` is one of ``accepted``, ``rejected``, or ``discarded``.  A proposal
is ``discarded`` when it appears after an earlier rejection in the same target
pass; discarded proposals are never included in acceptance/rejection
denominators.  Pass-level fields may be repeated on token rows and are counted
once per unique run/prompt/pass.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Iterable

METHOD_ORDER = ["untrained", "kd", "mask", "tv"]
METHOD_LABELS = {"untrained": "Untrained", "kd": "Standard KD", "mask": "Hard mask", "tv": "Soft TV"}
METHOD_COLORS = {"untrained": "#777777", "kd": "#3973ac", "mask": "#d95f02", "tv": "#1b9e77"}
CATEGORY_ORDER = ["numbers", "operators", "words", "formatting", "whitespace", "other"]
VALID_STATUSES = {"accepted", "rejected", "discarded"}
REQUIRED_FIELDS = {
    "run_id",
    "method",
    "seed",
    "mode",
    "gamma",
    "phase",
    "prompt_id",
    "pass_id",
    "proposal_index",
    "token_text",
    "status",
    "emitted_tokens",
    "pass_latency_ms",
    "baseline_latency_ms",
}


def token_category(token: str) -> str:
    """Map a decoded token to one mutually exclusive analysis category."""
    if token and token.isspace():
        return "whitespace"
    stripped = token.strip()
    if re.search(r"\d", stripped):
        return "numbers"
    if stripped and all(char in "+-*/=<>%^×÷" for char in stripped):
        return "operators"
    if stripped and any(char.isalpha() for char in stripped):
        return "words"
    if stripped and all(not char.isalnum() and not char.isspace() for char in stripped):
        return "formatting"
    return "other"


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            missing = REQUIRED_FIELDS - row.keys()
            if missing:
                raise ValueError(f"line {line_number}: missing fields {sorted(missing)}")
            if row["status"] not in VALID_STATUSES:
                raise ValueError(f"line {line_number}: invalid status {row['status']!r}")
            row["seed"] = int(row["seed"])
            row["gamma"] = int(row["gamma"])
            row["proposal_index"] = int(row["proposal_index"])
            for field in ("emitted_tokens", "pass_latency_ms", "baseline_latency_ms"):
                row[field] = float(row[field])
            rows.append(row)
    if not rows:
        raise ValueError("evaluation log is empty")
    return rows


def _group(rows: Iterable[dict[str, Any]], keys: tuple[str, ...]) -> dict[tuple[Any, ...], list[dict[str, Any]]]:
    result: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        result[tuple(row[key] for key in keys)].append(row)
    return result


def _ratio(rows: Iterable[dict[str, Any]]) -> float:
    evaluated = [row for row in rows if row["status"] in {"accepted", "rejected"}]
    return sum(row["status"] == "accepted" for row in evaluated) / len(evaluated) if evaluated else math.nan


def _seed_metric_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compute run metrics before averaging seeds (avoids token-count-weighted seeds)."""
    keys = ("method", "seed", "mode", "gamma", "phase")
    output: list[dict[str, Any]] = []
    for key, group in _group(rows, keys).items():
        passes = {}
        for row in group:
            pass_key = (row["run_id"], row["prompt_id"], row["pass_id"])
            passes.setdefault(pass_key, row)
        emitted = [row["emitted_tokens"] for row in passes.values()]
        speedups = [
            row["baseline_latency_ms"] / row["pass_latency_ms"] for row in passes.values() if row["pass_latency_ms"] > 0
        ]
        output.append(
            {
                **dict(zip(keys, key)),
                "acceptance_rate": _ratio(group),
                "tokens_per_target_pass": mean(emitted),
                "speedup": mean(speedups) if speedups else math.nan,
                "evaluated_proposals": sum(row["status"] != "discarded" for row in group),
                "discarded_proposals": sum(row["status"] == "discarded" for row in group),
            }
        )
    return output


def _summarize_seeds(seed_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    keys = ("method", "mode", "gamma", "phase")
    output = []
    for key, group in _group(seed_rows, keys).items():
        item = dict(zip(keys, key))
        item["n_seeds"] = len({row["seed"] for row in group})
        for metric in ("acceptance_rate", "tokens_per_target_pass", "speedup"):
            values = [float(row[metric]) for row in group if not math.isnan(float(row[metric]))]
            item[f"{metric}_mean"] = mean(values) if values else math.nan
            item[f"{metric}_std"] = stdev(values) if len(values) > 1 else 0.0
        output.append(item)
    return output


def _rejection_rows(rows: list[dict[str, Any]], dimension: str) -> list[dict[str, Any]]:
    evaluated = [row for row in rows if row["status"] != "discarded"]
    annotated = []
    for row in evaluated:
        if dimension == "category":
            value = token_category(str(row["token_text"]))
        else:
            value = int(row["proposal_index"])
        annotated.append({**row, "_dimension": value})
    output = []
    keys = ("method", "seed", "mode", "gamma", "phase", "_dimension")
    for key, group in _group(annotated, keys).items():
        denominator = len(group)
        output.append(
            {
                **dict(zip(("method", "seed", "mode", "gamma", "phase", dimension), key)),
                "rejection_rate": sum(row["status"] == "rejected" for row in group) / denominator,
                "evaluated_proposals": denominator,
            }
        )
    return output


def analyze(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Return seed metrics, seed summaries, and rejection breakdowns."""
    seed_metrics = _seed_metric_rows(rows)
    return {
        "seed_metrics": seed_metrics,
        "summary": _summarize_seeds(seed_metrics),
        "rejection_by_category": _rejection_rows(rows, "category"),
        "rejection_by_position": _rejection_rows(rows, "position"),
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _style(plt: Any) -> None:
    plt.rcParams.update(
        {"figure.dpi": 150, "savefig.dpi": 300, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False}
    )


def _bar(
    summary: list[dict[str, Any]],
    output: Path,
    metric: str,
    ylabel: str,
    *,
    gamma: int = 4,
    mode: str | None = None,
    synthetic: bool = False,
) -> None:
    import matplotlib.pyplot as plt

    selected = [
        r for r in summary if r["gamma"] == gamma and r["phase"] == "after" and (mode is None or r["mode"] == mode)
    ]
    if mode is None:
        selected = [r for r in selected if r["mode"] == "greedy"]
    lookup = {r["method"]: r for r in selected}
    methods = [m for m in METHOD_ORDER if m in lookup]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    values = [lookup[m][f"{metric}_mean"] for m in methods]
    errors = [lookup[m][f"{metric}_std"] for m in methods]
    ax.bar(
        [METHOD_LABELS[m] for m in methods], values, yerr=errors, capsize=4, color=[METHOD_COLORS[m] for m in methods]
    )
    ax.set_ylabel(ylabel)
    suffix = " — synthetic fixture" if synthetic else ""
    ax.set_title(f"{ylabel} at speculation length {gamma}{suffix}")
    fig.tight_layout()
    fig.savefig(output)
    plt.close(fig)


def make_figures(
    rows: list[dict[str, Any]], results: dict[str, list[dict[str, Any]]], output_dir: Path, synthetic: bool = False
) -> None:
    import matplotlib

    # Reports are file outputs; a non-interactive backend also works on headless
    # HPC nodes and avoids accidentally opening a GUI during batch evaluation.
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _style(plt)
    summary = results["summary"]
    suffix = " — synthetic fixture" if synthetic else ""
    _bar(
        summary, output_dir / "acceptance_method_gamma4.png", "acceptance_rate", "Acceptance rate", synthetic=synthetic
    )
    _bar(
        summary,
        output_dir / "tokens_per_target_pass.png",
        "tokens_per_target_pass",
        "Tokens per target pass",
        synthetic=synthetic,
    )

    # Greedy versus sampling, gamma=4, after training.
    selected = [r for r in summary if r["gamma"] == 4 and r["phase"] == "after"]
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    methods = [m for m in METHOD_ORDER if any(r["method"] == m for r in selected)]
    width = 0.36
    x = list(range(len(methods)))
    for offset, mode in ((-width / 2, "greedy"), (width / 2, "sampling")):
        values = [
            next((r["acceptance_rate_mean"] for r in selected if r["method"] == m and r["mode"] == mode), math.nan)
            for m in methods
        ]
        errors = [
            next((r["acceptance_rate_std"] for r in selected if r["method"] == m and r["mode"] == mode), 0.0)
            for m in methods
        ]
        ax.bar([v + offset for v in x], values, width, yerr=errors, capsize=3, label=mode.title())
    ax.set_xticks(x, [METHOD_LABELS[m] for m in methods])
    ax.set_ylabel("Acceptance rate")
    ax.set_title("Greedy versus sampling acceptance" + suffix)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_dir / "greedy_vs_sampling.png")
    plt.close(fig)

    # Acceptance versus speculation length.
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for method in methods:
        values = sorted(
            (r for r in summary if r["method"] == method and r["mode"] == "greedy" and r["phase"] == "after"),
            key=lambda r: r["gamma"],
        )
        ax.errorbar(
            [r["gamma"] for r in values],
            [r["acceptance_rate_mean"] for r in values],
            yerr=[r["acceptance_rate_std"] for r in values],
            marker="o",
            label=METHOD_LABELS[method],
            color=METHOD_COLORS[method],
        )
    ax.set_xlabel("Speculation length (gamma)")
    ax.set_ylabel("Acceptance rate")
    ax.set_xticks([1, 2, 3, 4, 5, 6, 8])
    ax.legend(frameon=False, ncol=2)
    ax.set_title("Acceptance versus speculation length" + suffix)
    fig.tight_layout()
    fig.savefig(output_dir / "acceptance_vs_gamma.png")
    plt.close(fig)

    # Rejection breakdowns use evaluated proposals only.
    for dimension, filename, order in (
        ("category", "rejection_by_category.png", CATEGORY_ORDER),
        ("position", "rejection_by_position.png", list(range(1, 9))),
    ):
        source = [
            r
            for r in results[f"rejection_by_{dimension}"]
            if r["gamma"] == 4 and r["mode"] == "greedy" and r["phase"] == "after"
        ]
        fig, ax = plt.subplots(figsize=(7.2, 4.0))
        for method in methods:
            points = []
            errors = []
            for value in order:
                vals = [r["rejection_rate"] for r in source if r["method"] == method and r[dimension] == value]
                points.append(mean(vals) if vals else math.nan)
                errors.append(stdev(vals) if len(vals) > 1 else 0.0)
            ax.errorbar(
                range(len(order)),
                points,
                yerr=errors,
                marker="o",
                label=METHOD_LABELS[method],
                color=METHOD_COLORS[method],
            )
        ax.set_xticks(range(len(order)), order, rotation=20 if dimension == "category" else 0)
        ax.set_xlabel("Token category" if dimension == "category" else "Proposal position")
        ax.set_ylabel("Rejection rate")
        ax.set_title(
            (
                "Rejection rate by token category"
                if dimension == "category"
                else "Rejection rate versus proposal position"
            )
            + suffix
        )
        ax.legend(frameon=False, ncol=2)
        fig.tight_layout()
        fig.savefig(output_dir / filename)
        plt.close(fig)

    # Before/after comparison table is visualized at gamma 4 greedy.
    selected_ba = [r for r in summary if r["gamma"] == 4 and r["mode"] == "greedy"]
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    width = 0.36
    for offset, phase in ((-width / 2, "before"), (width / 2, "after")):
        vals = [
            next((r["acceptance_rate_mean"] for r in selected_ba if r["method"] == m and r["phase"] == phase), math.nan)
            for m in methods
        ]
        ax.bar([i + offset for i in range(len(methods))], vals, width, label=phase.title())
    ax.set_xticks(range(len(methods)), [METHOD_LABELS[m] for m in methods])
    ax.set_ylabel("Acceptance rate")
    ax.legend(frameon=False)
    ax.set_title("Acceptance before and after post-training" + suffix)
    fig.tight_layout()
    fig.savefig(output_dir / "before_after.png")
    plt.close(fig)

    _qualitative_figure(rows, output_dir / "qualitative_examples.png", synthetic)


def _qualitative_figure(rows: list[dict[str, Any]], output: Path, synthetic: bool) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    groups = list(_group(rows, ("method", "seed", "mode", "gamma", "prompt_id", "pass_id")).values())[:3]
    fig, axes = plt.subplots(3, 1, figsize=(10, 3.8), squeeze=False)
    colors = {"accepted": "#b7e4c7", "rejected": "#ffadad", "discarded": "#dddddd"}
    for ax, group in zip(axes[:, 0], groups):
        ax.set_axis_off()
        x = 0.01
        for row in sorted(group, key=lambda r: r["proposal_index"]):
            text = str(row["token_text"]).replace("\n", "\\n") or "∅"
            width = min(0.18, 0.025 + 0.013 * len(text))
            ax.add_patch(Rectangle((x, 0.25), width, 0.5, transform=ax.transAxes, color=colors[row["status"]]))
            ax.text(x + width / 2, 0.5, text, ha="center", va="center", transform=ax.transAxes, fontsize=9)
            x += width + 0.008
        ax.text(
            0.99,
            0.5,
            f"{group[0]['method']} / {group[0]['mode']}",
            ha="right",
            va="center",
            transform=ax.transAxes,
            fontsize=8,
        )
    fig.suptitle(
        "Accepted (green), rejected (red), and discarded (gray) proposals"
        + (" — synthetic fixture" if synthetic else "")
    )
    fig.tight_layout()
    fig.savefig(output)
    plt.close(fig)


def synthetic_rows() -> list[dict[str, Any]]:
    """Create deterministic, clearly synthetic records for pipeline testing."""
    rng = random.Random(917)
    rows = []
    tokens = [" 12", "+", " apples", "\n", ".", " therefore", " 3", "="]
    base = {"untrained": 0.48, "kd": 0.62, "mask": 0.67, "tv": 0.66}
    for method in METHOD_ORDER:
        for seed in (0, 1, 2):
            for mode in ("greedy", "sampling"):
                for gamma in (1, 2, 3, 4, 5, 6, 8):
                    for phase in ("before", "after"):
                        probability = (0.46 if phase == "before" else base[method]) + (
                            0.015 if mode == "greedy" else -0.015
                        )
                        probability -= 0.012 * max(0, gamma - 4)
                        for pass_id in range(5):
                            rejected = False
                            accepted_count = 0
                            pass_rows = []
                            for position in range(1, gamma + 1):
                                if rejected:
                                    status = "discarded"
                                elif rng.random() < probability:
                                    status = "accepted"
                                    accepted_count += 1
                                else:
                                    status = "rejected"
                                    rejected = True
                                pass_rows.append(
                                    {
                                        "run_id": f"synthetic-{method}-{seed}-{mode}-{gamma}-{phase}",
                                        "method": method,
                                        "seed": seed,
                                        "mode": mode,
                                        "gamma": gamma,
                                        "phase": phase,
                                        "prompt_id": f"synthetic-prompt-{pass_id}",
                                        "pass_id": pass_id,
                                        "proposal_index": position,
                                        "token_text": tokens[(position + pass_id) % len(tokens)],
                                        "status": status,
                                    }
                                )
                            emitted = accepted_count if not rejected else accepted_count + 1
                            for row in pass_rows:
                                row.update(
                                    {
                                        "emitted_tokens": emitted,
                                        "pass_latency_ms": 20 + gamma * 0.7,
                                        "baseline_latency_ms": 22 * max(1, emitted),
                                    }
                                )
                                rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="per-proposal JSONL log in the schema above")
    parser.add_argument("--output-dir", type=Path, default=Path("docs/reports"))
    parser.add_argument("--synthetic", action="store_true", help="use clearly labeled generated fixture")
    args = parser.parse_args()
    if args.synthetic == (args.input is not None):
        parser.error("choose exactly one of --input or --synthetic")
    rows = synthetic_rows() if args.synthetic else load_jsonl(args.input)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.synthetic:
        fixture = args.output_dir / "synthetic_eval_fixture.jsonl"
        with fixture.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")
    results = analyze(rows)
    if args.synthetic:
        for table in results.values():
            for row in table:
                row["data_source"] = "synthetic_fixture_not_experimental_results"
    for name, table in results.items():
        _write_csv(args.output_dir / f"{name}.csv", table)
    make_figures(rows, results, args.output_dir, synthetic=args.synthetic)
    print(f"wrote {len(results)} tables and 7 figures to {args.output_dir}")


if __name__ == "__main__":
    main()
