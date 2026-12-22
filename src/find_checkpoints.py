"""Find trained draft checkpoints in any folder layout and name them <method>_seed<k>.

Works with any of these layouts, for example:
    checkpoints/mask/seed-0/model/                    (scripts/train.sh output)
    checkpoints 2/mask/seed-1/model/                  (the same, unzipped next to each other)
    upload_tv_seed_2/checkpoints/tv/seed-2/model/     (a zip extracted by Kaggle)
    kd_seed0/                                         (one folder per draft)

    python -m src.find_checkpoints DIR            # prints: path <tab> name <tab> method <tab> seed
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

METHODS = ("kd", "mask", "tv")
METHOD_RE = re.compile(r"(?:^|[^a-z])(kd|mask|tv)(?:[^a-z]|$)", re.IGNORECASE)
SEED_RE = re.compile(r"seed[-_ ]?(\d+)", re.IGNORECASE)
WEIGHTS = (
    "model.safetensors",
    "pytorch_model.bin",
    "model.safetensors.index.json",
    "pytorch_model.bin.index.json",
)


def is_model_dir(path: Path) -> bool:
    return (path / "config.json").exists() and any((path / w).exists() for w in WEIGHTS)


def label(path: Path, root: Path) -> tuple[str, int] | None:
    """(method, seed) from the path below `root`, reading the deepest folder names first."""
    parts = list(path.relative_to(root).parts) if path != root else [path.name]
    method = seed = None
    for part in reversed(parts):
        if method is None:
            m = METHOD_RE.search(part)
            method = m.group(1).lower() if m else None
        if seed is None:
            s = SEED_RE.search(part)
            seed = int(s.group(1)) if s else None
    return (method, seed) if method and seed is not None else None


def find_checkpoints(root: str | Path) -> list[dict]:
    root = Path(root)
    found, seen = [], {}
    for cfg in sorted(root.rglob("config.json")):
        path = cfg.parent
        if "__MACOSX" in path.parts or not is_model_dir(path):
            continue
        lab = label(path, root)
        if lab is None:
            print(f"skip (cannot tell method/seed): {path}", file=sys.stderr)
            continue
        method, seed = lab
        name = f"{method}_seed{seed}"
        if name in seen:
            print(f"skip duplicate {name}: {path} (already using {seen[name]})", file=sys.stderr)
            continue
        seen[name] = path
        found.append({"path": str(path), "name": name, "method": method, "seed": seed})
    order = {m: i for i, m in enumerate(METHODS)}
    return sorted(found, key=lambda r: (order.get(r["method"], 9), r["seed"]))


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("usage: python -m src.find_checkpoints DIR")
    rows = find_checkpoints(sys.argv[1])
    if not rows:
        sys.exit(f"no checkpoints found under {sys.argv[1]}")
    for r in rows:
        print(f"{r['path']}\t{r['name']}\t{r['method']}\t{r['seed']}")


if __name__ == "__main__":
    main()
