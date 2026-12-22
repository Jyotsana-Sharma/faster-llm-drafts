"""Deterministic GSM8K splits and teacher-generated distillation data.

No teacher probabilities are persisted: they are recomputed by the frozen target
while training. The on-disk answer mask marks token identities; src.losses
shifts it by one to align causal next-token predictions.

Usage:
  python -m src.data prepare --output-dir data --seed 42
  python -m src.data check-tokenizers
  python -m src.data generate --split train --data-dir data
  python -m src.data generate --split val --data-dir data
  python -m src.data validate --data-path data/generated/train.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

import torch
from torch import Tensor
from torch.utils.data import Dataset

DEFAULT_DRAFT = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_TARGET = "Qwen/Qwen2.5-3B-Instruct"
DATASET_REPO = "openai/gsm8k"
DATASET_CONFIG = "main"


def write_jsonl(path: str | Path, records: Iterable[Mapping[str, Any]]) -> int:
    """Write JSONL (overwrite) and return its record count."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with destination.open("w", encoding="utf-8") as f:
        for row in records:
            f.write(json.dumps(dict(row), ensure_ascii=False) + "\n")
            count += 1
    return count


def read_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if line.strip():
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{lineno}: invalid JSONL record") from exc
                if not isinstance(record, dict):
                    raise ValueError(f"{path}:{lineno}: expected JSON object")
                yield record


def make_gsm8k_splits(
    train_questions: Sequence[str],
    test_questions: Sequence[str],
    *,
    seed: int = 42,
    val_size: int = 500,
    test_size: int = 300,
) -> dict[str, list[dict[str, Any]]]:
    """Deterministic non-overlapping train/val and held-out test questions.

    Official source indices for train/validation never overlap. The official
    test source is also distinct. If the source has duplicate question TEXT
    across rows, text-level deduplication would need a separate audit.
    """
    if val_size <= 0 or val_size >= len(train_questions):
        raise ValueError("val_size must be positive and smaller than training split")
    if test_size <= 0 or test_size > len(test_questions):
        raise ValueError("test_size must be positive and at most the test split size")
    train_order = list(range(len(train_questions)))
    test_order = list(range(len(test_questions)))
    random.Random(seed).shuffle(train_order)
    random.Random(seed + 1).shuffle(test_order)
    partitions = {"val": train_order[:val_size], "train": train_order[val_size:], "test": test_order[:test_size]}
    out: dict[str, list[dict[str, Any]]] = {}
    for name, indices in partitions.items():
        origin = "test" if name == "test" else "train"
        questions = test_questions if name == "test" else train_questions
        out[name] = [
            {"id": f"gsm8k-{origin}-{i:05d}", "question": str(questions[i]), "origin_split": origin, "origin_index": i}
            for i in indices
        ]
    return out


def prepare_gsm8k(*, output_dir: Path, seed: int = 42, val_size: int = 500, test_size: int = 300) -> dict[str, Any]:
    """Download official GSM8K, generate auditable raw prompt splits."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("Install requirements-gpu.txt for 'datasets' before preparing GSM8K") from exc
    source = load_dataset(DATASET_REPO, DATASET_CONFIG)
    if len(source["train"]) != 7473 or len(source["test"]) != 1319:
        raise ValueError(
            f"GSM8K data counts differ from the reviewed project plan: "
            f"{len(source['train'])} training, {len(source['test'])} test"
        )
    splits = make_gsm8k_splits(
        [row["question"] for row in source["train"]],
        [row["question"] for row in source["test"]],
        seed=seed,
        val_size=val_size,
        test_size=test_size,
    )
    split_dir = output_dir / "splits"
    manifest: dict[str, Any] = {
        "dataset": DATASET_REPO,
        "config": DATASET_CONFIG,
        "seed": seed,
        "val_size": val_size,
        "test_size": test_size,
        "train_source_size": len(source["train"]),
        "test_source_size": len(source["test"]),
        "splits": {},
        "note": (
            "Official GSM8K reference answers are intentionally not saved or used; "
            "only teacher completions are distilled."
        ),
    }
    if split_dir.exists() and any(split_dir.glob("*_prompts.jsonl")):
        raise FileExistsError(f"{split_dir} already contains prompt splits; refusing to silently change the dataset")
    for name, records in splits.items():
        path = split_dir / f"{name}_prompts.jsonl"
        write_jsonl(path, records)
        manifest["splits"][name] = {
            "count": len(records),
            "path": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    (split_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def format_question(question: str, tokenizer: Any) -> list[int]:
    """Use a single shared chat-template prompt for A/B/C, without an answer."""
    tokens = tokenizer.apply_chat_template(
        [{"role": "user", "content": question}],
        tokenize=True,
        add_generation_prompt=True,
    )
    if isinstance(tokens, dict):
        tokens = tokens["input_ids"]
    if isinstance(tokens, torch.Tensor):
        tokens = tokens.tolist()
    if tokens and isinstance(tokens[0], list):
        tokens = tokens[0]
    if not tokens:
        raise ValueError("chat template produced no token IDs")
    return [int(x) for x in tokens]


def assert_matching_tokenizers(draft_tokenizer: Any, target_tokenizer: Any) -> dict[str, Any]:
    """Reject incompatible IDs, chat template and EOS semantics before any run."""
    for name in ("vocab_size", "eos_token_id"):
        d, t = getattr(draft_tokenizer, name), getattr(target_tokenizer, name)
        if d != t:
            raise ValueError(f"draft/target {name} mismatch: {d!r} vs {t!r}")
    if len(draft_tokenizer) != len(target_tokenizer):
        raise ValueError("draft/target tokenizer sizes differ")
    if getattr(draft_tokenizer, "chat_template", None) != getattr(target_tokenizer, "chat_template", None):
        raise ValueError("draft/target chat templates differ")
    for sample in ("What is 17 + 26?", "Compute 8 × 9 and explain.", "Find x if x + 3 = 7.\nFinal answer:"):
        if format_question(sample, draft_tokenizer) != format_question(sample, target_tokenizer):
            raise ValueError("draft/target chat template produces different token IDs")
    if hasattr(draft_tokenizer, "get_vocab") and hasattr(target_tokenizer, "get_vocab"):
        if draft_tokenizer.get_vocab() != target_tokenizer.get_vocab():
            raise ValueError("draft/target token-to-ID mappings differ")
    return {
        "vocab_size": int(draft_tokenizer.vocab_size),
        "tokenizer_size": len(target_tokenizer),
        "eos_token_id": target_tokenizer.eos_token_id,
        "compatible": True,
    }


def _generated_completion(all_ids: Sequence[int], padded_prompt_width: int, eos_ids: Sequence[int]) -> list[int]:
    completion = [int(i) for i in all_ids[padded_prompt_width:]]
    for index, token in enumerate(completion):
        if token in eos_ids:
            return completion[: index + 1]
    return completion


def generate_teacher_answers(
    *,
    prompt_path: Path,
    output_path: Path,
    tokenizer: Any,
    target: Any,
    target_model_name: str,
    batch_size: int = 4,
    max_new_tokens: int = 256,
    device: str = "cuda",
    limit: int | None = None,
    answer_model_name: str | None = None,
    answer_source: str = "target",
) -> dict[str, Any]:
    """Generate greedy teacher answers with left padding, resumable JSONL.

    Every output stores exact chat-template prompt token IDs followed by target
    answer token IDs. Only the latter receive ``answer_mask=True``.
    """
    if answer_source not in {"target", "draft"}:
        raise ValueError("answer_source must be target or draft")
    answer_model_name = answer_model_name or target_model_name
    if batch_size < 1 or max_new_tokens < 1:
        raise ValueError("batch_size and max_new_tokens must be positive")
    prompts = list(read_jsonl(prompt_path))
    if limit is not None:
        prompts = prompts[:limit]
    if len({r["id"] for r in prompts}) != len(prompts):
        raise ValueError("duplicate prompt IDs in input file")
    existing = list(read_jsonl(output_path)) if output_path.exists() else []
    indexed = {r["id"]: r for r in existing}
    if len(indexed) != len(existing):
        raise ValueError("duplicate generated IDs in output file")
    prompt_map = {r["id"]: r for r in prompts}
    for record in existing:
        pid = record["id"]
        if pid not in prompt_map:
            raise ValueError(f"output contains ID {pid} absent from selected prompt split")
        if (
            record.get("target_model") != target_model_name
            or record.get("max_new_tokens") != max_new_tokens
            or record.get("answer_model", target_model_name) != answer_model_name
            or record.get("answer_source", "target") != answer_source
        ):
            raise ValueError(f"output {pid} created with different teacher/max_new_tokens; choose a new output path")
        expected = format_question(prompt_map[pid]["question"], tokenizer)
        if record["input_ids"][: len(expected)] != expected:
            raise ValueError(f"prompt token IDs changed for existing record {pid}")
    pending = [r for r in prompts if r["id"] not in indexed]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    old_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    eos = tokenizer.eos_token_id
    eos_ids = [eos] if isinstance(eos, int) else list(eos)
    target.eval()
    try:
        with output_path.open("a", encoding="utf-8") as f:
            for start in range(0, len(pending), batch_size):
                batch = pending[start : start + batch_size]
                token_lists = [format_question(item["question"], tokenizer) for item in batch]
                padded = tokenizer.pad({"input_ids": token_lists}, padding=True, return_tensors="pt")
                width = padded["input_ids"].shape[1]
                inputs = {
                    key: value.to(device) for key, value in padded.items() if key in {"input_ids", "attention_mask"}
                }
                with torch.no_grad():
                    outputs = target.generate(
                        **inputs,
                        do_sample=False,
                        max_new_tokens=max_new_tokens,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                    )
                for item, prompt_ids, sequence in zip(batch, token_lists, outputs.tolist()):
                    completion = _generated_completion(sequence, width, eos_ids)
                    if not completion:
                        raise RuntimeError(f"teacher generated no tokens for {item['id']}")
                    ids = prompt_ids + completion
                    record = {
                        "id": item["id"],
                        "origin_split": item["origin_split"],
                        "origin_index": item["origin_index"],
                        "question": item["question"],
                        "input_ids": ids,
                        "answer_mask": [False] * len(prompt_ids) + [True] * len(completion),
                        "prompt_length": len(prompt_ids),
                        "answer_length": len(completion),
                        "target_model": target_model_name,
                        "answer_model": answer_model_name,
                        "answer_source": answer_source,
                        "max_new_tokens": max_new_tokens,
                        "finished_with_eos": completion[-1] in eos_ids,
                    }
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                f.flush()
                print(
                    json.dumps({"generated": start + len(batch), "pending": len(pending), "total": len(prompts)}),
                    flush=True,
                )
    finally:
        tokenizer.padding_side = old_padding_side
    return {
        "total": len(prompts),
        "previously_generated": len(existing),
        "newly_generated": len(pending),
        "output": str(output_path),
    }


class TeacherAnswerDataset(Dataset[dict[str, Tensor]]):
    """Validated in-memory examples for causal distillation."""

    def __init__(self, examples: list[dict[str, Tensor]]) -> None:
        if not examples:
            raise ValueError("training dataset is empty")
        self.examples = examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        return self.examples[index]


def _parse_example(row: dict[str, Any], tokenizer: Any, max_length: int, lineno: int) -> dict[str, Tensor]:
    if "input_ids" in row:
        if "answer_mask" not in row:
            raise ValueError(f"line {lineno}: input_ids without answer_mask")
        ids = [int(x) for x in row["input_ids"]]
        if not all(isinstance(x, (bool, int)) and x in (0, 1, False, True) for x in row["answer_mask"]):
            raise ValueError(f"line {lineno}: answer_mask must contain only booleans or 0/1")
        mask = [bool(x) for x in row["answer_mask"]]
    else:
        if "prompt" not in row or "answer" not in row:
            raise ValueError(f"line {lineno}: expected input_ids+answer_mask or prompt+answer")
        prompt_ids = tokenizer(str(row["prompt"]), add_special_tokens=True)["input_ids"]
        answer_ids = tokenizer(str(row["answer"]), add_special_tokens=False)["input_ids"]
        ids = list(map(int, prompt_ids + answer_ids))
        mask = [False] * len(prompt_ids) + [True] * len(answer_ids)
    if len(ids) != len(mask):
        raise ValueError(f"line {lineno}: input_ids and answer_mask lengths differ")
    if (
        not mask
        or not any(mask)
        or mask[0]
        or mask != ([False] * mask.index(True) + [True] * (len(mask) - mask.index(True)))
    ):
        raise ValueError(f"line {lineno}: answer_mask must mark a contiguous answer suffix after a prompt")
    # Cache once per fixed tokenizer, not once per token or example.
    # The tokenizer vocabulary must not be mutated during a dataset load.
    if not hasattr(tokenizer, "_kd_cached_vocab_size"):
        tokenizer._kd_cached_vocab_size = len(tokenizer)
    vocab_size = tokenizer._kd_cached_vocab_size
    if not ids or not all(0 <= token < vocab_size for token in ids):
        raise ValueError(f"line {lineno}: token ID outside tokenizer vocabulary")
    # Retain the prompt/answer boundary: truncate answer from the RIGHT, never
    # left-truncate the chat prefix or silently train on prompt positions.
    ids, mask = ids[:max_length], mask[:max_length]
    if len(ids) < 2 or not any(mask[1:]):
        raise ValueError(f"line {lineno}: no answer token has a causal predictor within max_length={max_length}")
    return {"input_ids": torch.tensor(ids, dtype=torch.long), "answer_mask": torch.tensor(mask, dtype=torch.bool)}


def load_teacher_jsonl(path: str | Path, tokenizer: Any, max_length: int = 1024) -> TeacherAnswerDataset:
    """Read exact teacher token IDs and mask; no on-the-fly teacher decoding."""
    if max_length < 2:
        raise ValueError("max_length must be at least 2")
    records = [_parse_example(row, tokenizer, max_length, idx) for idx, row in enumerate(read_jsonl(path), 1)]
    return TeacherAnswerDataset(records)


def make_collator(pad_token_id: int):
    """Right-pad training batches (generation uses left padding separately)."""

    def collate(batch: Iterable[dict[str, Tensor]]) -> dict[str, Tensor]:
        items = list(batch)
        width = max(item["input_ids"].numel() for item in items)
        input_ids = torch.full((len(items), width), pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((len(items), width), dtype=torch.long)
        answer_mask = torch.zeros((len(items), width), dtype=torch.bool)
        for index, item in enumerate(items):
            n = item["input_ids"].numel()
            input_ids[index, :n] = item["input_ids"]
            attention_mask[index, :n] = 1
            answer_mask[index, :n] = item["answer_mask"]
        return {"input_ids": input_ids, "attention_mask": attention_mask, "answer_mask": answer_mask}

    return collate


def validate_answer_file(path: str | Path, tokenizer: Any, *, expected_model: str | None = None) -> dict[str, Any]:
    ids = set()
    counts: Counter[str] = Counter()
    total_answer = 0
    for i, record in enumerate(read_jsonl(path), 1):
        parsed = _parse_example(record, tokenizer, 10**9, i)
        rid = record.get("id", str(i))
        if rid in ids:
            raise ValueError(f"duplicate ID {rid} in {path}")
        ids.add(rid)
        if expected_model and record.get("target_model") != expected_model:
            raise ValueError(f"teacher mismatch for record {rid}: {record.get('target_model')!r}")
        total_answer += int(parsed["answer_mask"].sum())
        counts[str(record.get("origin_split", "unknown"))] += 1
    if not ids:
        raise ValueError(f"{path} is empty")
    return {
        "records": len(ids),
        "answer_tokens": total_answer,
        "source_splits": dict(counts),
        "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
    }


def _cli() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare", help="download GSM8K and save deterministic train/val/test prompt splits")
    prep.add_argument("--output-dir", type=Path, default=Path("data"))
    prep.add_argument("--seed", type=int, default=42)
    prep.add_argument("--val-size", type=int, default=500)
    prep.add_argument("--test-size", type=int, default=300)
    compat = sub.add_parser("check-tokenizers", help="assert draft/target tokenizer and chat template agree")
    compat.add_argument("--draft-model", default=DEFAULT_DRAFT)
    compat.add_argument("--target-model", default=DEFAULT_TARGET)
    generate = sub.add_parser("generate", help="generate resumable greedy target answers")
    generate.add_argument("--split", choices=["train", "val"], required=True)
    generate.add_argument(
        "--answer-source",
        choices=["target", "draft"],
        default="target",
        help="draft=OPTIONAL on-policy data, NOT part of the main equal-budget comparison",
    )
    generate.add_argument("--data-dir", type=Path, default=Path("data"))
    generate.add_argument("--draft-model", default=DEFAULT_DRAFT)
    generate.add_argument("--target-model", default=DEFAULT_TARGET)
    generate.add_argument("--batch-size", type=int, default=4)
    generate.add_argument("--max-new-tokens", type=int, default=256)
    generate.add_argument("--limit", type=int, help="small first-N subset for shared integration test")
    generate.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    check = sub.add_parser("validate", help="validate teacher-answer JSONL")
    check.add_argument("--data-path", required=True, type=Path)
    check.add_argument("--draft-model", default=DEFAULT_DRAFT)
    check.add_argument("--target-model", default=None)
    return parser.parse_args()


def main() -> None:
    args = _cli()
    if args.command == "prepare":
        print(
            json.dumps(
                prepare_gsm8k(
                    output_dir=args.output_dir, seed=args.seed, val_size=args.val_size, test_size=args.test_size
                ),
                indent=2,
            )
        )
        return
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise SystemExit("install requirements-gpu.txt to use model tokenizers and target generation") from exc
    draft_tok = AutoTokenizer.from_pretrained(args.draft_model)
    if args.command == "validate":
        print(json.dumps(validate_answer_file(args.data_path, draft_tok, expected_model=args.target_model), indent=2))
        return
    target_tok = AutoTokenizer.from_pretrained(args.target_model)
    print(json.dumps(assert_matching_tokenizers(draft_tok, target_tok)))
    if args.command == "check-tokenizers":
        return
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable; run teacher generation on A100 or pass --device cpu (very slow)")
    if args.answer_source == "draft" and args.split != "train":
        raise SystemExit("optional on-policy data must use GSM8K train split, never validation or test")
    dtype = (
        torch.bfloat16
        if args.device == "cuda" and torch.cuda.is_bf16_supported()
        else (torch.float16 if args.device == "cuda" else torch.float32)
    )
    generator_name = args.target_model if args.answer_source == "target" else args.draft_model
    generator = AutoModelForCausalLM.from_pretrained(generator_name, dtype=dtype).to(args.device)
    if generator.config.vocab_size < len(target_tok):
        raise ValueError("generator model output vocabulary is smaller than the tokenizer")
    split_path = args.data_dir / "splits" / f"{args.split}_prompts.jsonl"
    filename = f"{args.split}.jsonl" if args.answer_source == "target" else "train_on_policy.jsonl"
    out_path = args.data_dir / "generated" / filename
    print(
        json.dumps(
            generate_teacher_answers(
                prompt_path=split_path,
                output_path=out_path,
                tokenizer=target_tok,
                target=generator,
                target_model_name=args.target_model,
                batch_size=args.batch_size,
                max_new_tokens=args.max_new_tokens,
                device=args.device,
                limit=args.limit,
                answer_model_name=generator_name,
                answer_source=args.answer_source,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
