"""Save tiny stand-in checkpoints (target, draft, word-level tokenizer, fake GSM8K) for CLI smoke tests.

Usage: python tests/make_tiny_checkpoints.py /tmp/tiny
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tokenizers import Tokenizer, models, pre_tokenizers  # noqa: E402
from transformers import GenerationConfig, PreTrainedTokenizerFast  # noqa: E402

from tests.tiny_models import make_pair  # noqa: E402

WORDS = (
    "<pad> <|im_end|> <|endoftext|> <unk> <|im_start|> user assistant system #### "
    "the a of to and in is was how many each has had more than total left apples "
    "she he they buys sells gives day week dollars for 0 1 2 3 4 5 6 7 8 9 10 12 15 20 "
    "48 72 clips friends april may solve step by problem write final answer"
).split()


def main(out: str) -> None:
    out = Path(out)
    vocab = {w: i for i, w in enumerate(WORDS[:64])}
    assert len(vocab) == 64, len(vocab)
    tk = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="<unk>", pad_token="<pad>", eos_token="<|im_end|>")
    tok.chat_template = (
        "{% for m in messages %}<|im_start|> {{ m['role'] }} {{ m['content'] }} <|im_end|> {% endfor %}"
        "{% if add_generation_prompt %}<|im_start|> assistant {% endif %}"
    )
    target, draft = make_pair(noise=0.35)
    for name, model in (("target", target), ("draft", draft)):
        model.generation_config = GenerationConfig(eos_token_id=[1, 2], pad_token_id=0)
        model.save_pretrained(out / name)
        tok.save_pretrained(out / name)
    qs = [
        {"question": "she has 12 apples and buys 5 more how many apples", "answer": "#### 17"},
        {"question": "48 friends in april and 72 in may how many total", "answer": "#### 120"},
        {"question": "he sells 3 clips each day for a week", "answer": "#### 21"},
        {"question": "they had 20 dollars and gives 8 how many left", "answer": "#### 12"},
    ] * 4
    with open(out / "gsm8k_test.jsonl", "w") as fh:
        for i, q in enumerate(qs):
            fh.write(json.dumps({"question": f"{q['question']} {i % 10}", "answer": q["answer"]}) + "\n")
    print("saved tiny checkpoints to", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/tmp/tiny")
