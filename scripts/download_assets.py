"""Download the models and GSM8K once, on a machine with internet (e.g. an HPC login node).

    python scripts/download_assets.py --out assets

Then on compute nodes without internet:
    export HF_HOME=$PWD/assets/hf_cache          # models load from the local cache
    export DATA=$PWD/assets/gsm8k_test.jsonl      # run.sh passes this to --data
"""

import argparse
import json
import os
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="assets")
    ap.add_argument(
        "--models",
        nargs="+",
        default=["Qwen/Qwen2.5-3B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct"],
    )
    args = ap.parse_args()
    out = Path(args.out)
    os.environ.setdefault("HF_HOME", str(out / "hf_cache"))
    from datasets import load_dataset
    from huggingface_hub import snapshot_download

    for name in args.models:
        path = snapshot_download(name, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "merges.txt"])
        print("model ready:", name, "->", path)
    for split in ("train", "test"):
        rows = load_dataset("openai/gsm8k", "main", split=split)
        dest = out / f"gsm8k_{split}.jsonl"
        dest.parent.mkdir(parents=True, exist_ok=True)
        with open(dest, "w") as fh:
            for r in rows:
                fh.write(json.dumps({"question": r["question"], "answer": r["answer"]}) + "\n")
        print(f"GSM8K {split}: {len(rows)} rows -> {dest}")


if __name__ == "__main__":
    main()
