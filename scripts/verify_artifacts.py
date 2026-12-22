#!/usr/bin/env python3
"""Fail fast unless the exact data splits and baseline training metrics are present."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

EXPECTED = {
    "data/generated/train.jsonl": ("bafd46c920b21a0854a1899773abbc59414ffbcb0f69a11ca571f7f604e20d4a", 6973),
    "data/generated/val.jsonl": ("2e07b3b9ef9ee3dd1b956e8798b7e6a48afbd5e74cd018aa5d0c5bf5bddf3ac8", 500),
    "data/splits/train_prompts.jsonl": ("3163aaeae50e036b130daaec591eb2ce2bebe9aff949c753aeb78f0d8e00d286", 6973),
    "data/splits/val_prompts.jsonl": ("cf25d6d02d9ebf175ba8148596c69a8826a261a0fce81075fb5ae349aaaa692a", 500),
    "data/splits/test_prompts.jsonl": ("5f63c2247dc4068948a4fd1a158d5d401d7493e60f21faa6881d85167dc6ea56", 300),
}


def digest_and_lines(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    lines = 0
    with path.open("rb") as handle:
        for line in handle:
            digest.update(line)
            lines += 1
    return digest.hexdigest(), lines


def main() -> None:
    failures: list[str] = []
    observed: dict[str, tuple[str, int]] = {}
    for name, expected in EXPECTED.items():
        path = Path(name)
        if not path.is_file():
            failures.append(f"missing {name}")
            continue
        observed[name] = digest_and_lines(path)
        if observed[name] != expected:
            failures.append(f"{name}: observed {observed[name]}, expected {expected}")

    manifest_path = Path("data/splits/manifest.json")
    if not manifest_path.is_file():
        failures.append("missing data/splits/manifest.json")
    else:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for split in ("train", "val", "test"):
            entry = manifest["splits"][split]
            expected_hash, expected_count = EXPECTED[f"data/splits/{split}_prompts.jsonl"]
            if (entry["sha256"], entry["count"]) != (expected_hash, expected_count):
                failures.append(f"manifest {split} entry does not match the verified prompt split")

    train_hash = EXPECTED["data/generated/train.jsonl"][0]
    val_hash = EXPECTED["data/generated/val.jsonl"][0]
    for seed in (0, 1, 2):
        path = Path(f"checkpoints/kd/seed-{seed}/training_metrics.json")
        if not path.is_file():
            failures.append(f"missing baseline training metrics: {path}")
            continue
        metrics = json.loads(path.read_text(encoding="utf-8"))
        expected_fields = {
            "method": "kd",
            "seed": seed,
            "learning_rate": 1e-5,
            "optimizer_steps": 436,
            "micro_steps": 3488,
            "epochs_completed": 2,
            "effective_batch_size": 32,
            "train_examples_used": 6973,
            "validation_examples_used": 500,
            "draft_model": "Qwen/Qwen2.5-0.5B-Instruct",
            "target_model": "Qwen/Qwen2.5-3B-Instruct",
            "precision": "bf16",
            "lora": False,
            "train_sha256": train_hash,
            "validation_sha256": val_hash,
            "valid_full_experiment": True,
        }
        for key, expected_value in expected_fields.items():
            if metrics.get(key) != expected_value:
                failures.append(f"{path}: {key}={metrics.get(key)!r}, expected {expected_value!r}")

    if failures:
        raise SystemExit("Artifact verification FAILED:\n- " + "\n- ".join(failures))
    print("Artifact verification passed")
    for name, (digest, lines) in observed.items():
        print(f"{digest}  {lines:5d} lines  {name}")
    print("All KD seeds reference the same verified train/validation hashes and equal training budget.")


if __name__ == "__main__":
    main()
