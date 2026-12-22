"""Prompt formatting shared by the whole team.

Everyone (data generation, training, evaluation) must build prompts with
`encode_prompt`, so the draft is trained and evaluated on exactly the same text.
"""

from __future__ import annotations

import json
from pathlib import Path

INSTRUCTION = (
    "Solve the problem step by step. Write the final numeric answer on the last line in the form '#### <answer>'."
)
# "plain" is exactly the training data's `format_question` (src/data.py): the question alone as the user turn,
# with Qwen's default system prompt added by the chat template. The drafts were trained on this format, so it is
# the default for evaluation. "instruct" appends the instruction line above (the format of the first baseline runs).
PROMPT_STYLES = ("plain", "instruct")
DEFAULT_STYLE = "plain"


def build_messages(question: str, style: str = DEFAULT_STYLE) -> list[dict]:
    """Chat messages for one GSM8K question."""
    if style == "plain":
        return [{"role": "user", "content": question}]
    if style == "instruct":
        return [{"role": "user", "content": f"{question.strip()}\n\n{INSTRUCTION}"}]
    raise ValueError(f"unknown prompt style {style!r}; use one of {PROMPT_STYLES}")


def encode_prompt(tokenizer, question: str, style: str = DEFAULT_STYLE) -> list[int]:
    """Token ids of the chat-formatted prompt, ending with the assistant turn header."""
    ids = tokenizer.apply_chat_template(build_messages(question, style), add_generation_prompt=True, tokenize=True)
    if isinstance(ids, dict):  # some tokenizer versions return a BatchEncoding
        ids = ids["input_ids"]
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return [int(x) for x in ids]


def check_prompt_format(tokenizer, records_path: str, style: str = DEFAULT_STYLE, n: int = 20) -> dict:
    """Compare our prompt ids with the prompt part of the generated training records (input_ids[:prompt_length])."""
    rows = read_jsonl(records_path)[:n]
    same = sum(encode_prompt(tokenizer, r["question"], style) == r["input_ids"][: r["prompt_length"]] for r in rows)
    return {"records": len(rows), "identical_prompts": same, "ok": same == len(rows)}


def load_gsm8k(split: str = "test", n: int | None = None, path: str | None = None) -> list[dict]:
    """GSM8K rows as dicts with 'question' (and 'answer' when available).

    `path` reads a local JSONL file: either full GSM8K rows, or the split files in data/splits/
    (data/splits/test_prompts.jsonl), which hold only the question plus its GSM8K origin index. For those, the
    reference answer is looked up in GSM8K when the `datasets` library can reach it (used only for the
    target-accuracy sanity check); otherwise 'answer' stays missing.
    Without `path`, downloads `openai/gsm8k`. The first `n` rows are used.
    """
    if path:
        with open(path) as fh:
            rows = [json.loads(line) for line in fh if line.strip()]
    else:
        from datasets import load_dataset

        rows = [dict(r) for r in load_dataset("openai/gsm8k", "main", split=split)]
    rows = rows[:n] if n else rows
    if rows and "answer" not in rows[0] and "origin_index" in rows[0]:
        attach_answers(rows)
    return rows


def attach_answers(rows: list[dict]) -> None:
    """Best effort: fill 'answer' from GSM8K using each row's origin_split / origin_index."""
    try:
        from datasets import load_dataset

        cache = {}
        for r in rows:
            split = r.get("origin_split", "test")
            if split not in cache:
                cache[split] = load_dataset("openai/gsm8k", "main", split=split)
            src = cache[split][int(r["origin_index"])]
            if src["question"].strip() == r["question"].strip():
                r["answer"] = src["answer"]
    except Exception as err:  # offline: accuracy is only a sanity check
        print(f"note: GSM8K answers not attached ({type(err).__name__}); accuracy will be skipped", flush=True)


def save_jsonl(rows, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]
