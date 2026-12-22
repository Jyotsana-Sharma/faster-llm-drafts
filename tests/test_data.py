"""Data tests: split isolation, tokenizer equality, masks, batching, resume."""

import pytest
import torch

from src.data import (
    _generated_completion,
    assert_matching_tokenizers,
    format_question,
    generate_teacher_answers,
    load_teacher_jsonl,
    make_collator,
    make_gsm8k_splits,
    read_jsonl,
    validate_answer_file,
    write_jsonl,
)


class ToyTokenizer:
    vocab_size = 32
    eos_token_id = 2
    eos_token = "[EOS]"
    pad_token_id = 0
    padding_side = "right"
    chat_template = "toy-user-assistant-template"

    def __len__(self):
        return 32

    def apply_chat_template(self, conversation, tokenize=True, add_generation_prompt=True):
        assert tokenize and add_generation_prompt
        return [1] + [3 + (ord(c) % 20) for c in conversation[0]["content"]] + [24]

    def get_vocab(self):
        return {str(i): i for i in range(32)}

    def pad(self, examples, padding, return_tensors):
        assert padding and return_tensors == "pt"
        rows = examples["input_ids"]
        width = max(map(len, rows))
        if self.padding_side == "left":
            ids = [[0] * (width - len(row)) + row for row in rows]
            attention = [[0] * (width - len(row)) + [1] * len(row) for row in rows]
        else:
            ids = [row + [0] * (width - len(row)) for row in rows]
            attention = [[1] * len(row) + [0] * (width - len(row)) for row in rows]
        return {"input_ids": torch.tensor(ids), "attention_mask": torch.tensor(attention)}


class ToyTarget:
    def eval(self):
        return self

    def generate(self, input_ids, attention_mask, **kwargs):
        assert kwargs["do_sample"] is False
        # Teacher always writes one token then EOS, in a batch.
        return torch.cat([input_ids, torch.tensor([[9, 2]] * input_ids.shape[0])], dim=1)


def test_gsm8k_split_counts_and_disjointness():
    train = [f"train-{i}" for i in range(7473)]
    test = [f"test-{i}" for i in range(1319)]
    partitions = make_gsm8k_splits(train, test)
    assert list(map(len, [partitions[k] for k in ("train", "val", "test")])) == [6973, 500, 300]
    id_sets = [set(r["id"] for r in records) for records in partitions.values()]
    assert not any(id_sets[i] & id_sets[j] for i in range(3) for j in range(i + 1, 3))
    assert partitions == make_gsm8k_splits(train, test, seed=42)
    assert partitions != make_gsm8k_splits(train, test, seed=43)
    assert set(x["origin_split"] for x in partitions["val"]) == {"train"}
    assert set(x["origin_split"] for x in partitions["test"]) == {"test"}


@pytest.mark.parametrize("n_val,n_test", [(0, 2), (3, 2), (1, 0), (1, 4)])
def test_invalid_split_sizes(n_val, n_test):
    with pytest.raises(ValueError):
        make_gsm8k_splits(["a", "b", "c"], ["t0", "t1"], val_size=n_val, test_size=n_test)


def test_matching_tokenizers_and_mismatch():
    a = ToyTokenizer()
    b = ToyTokenizer()
    assert assert_matching_tokenizers(a, b)["compatible"]
    b.chat_template = "different"
    with pytest.raises(ValueError, match="templates differ"):
        assert_matching_tokenizers(a, b)


def test_generation_left_padding_exact_prompt_boundary_and_resume(tmp_path):
    prompts = [
        {"id": "gsm8k-train-00000", "question": "2+3", "origin_split": "train", "origin_index": 0},
        {"id": "gsm8k-train-00001", "question": "11", "origin_split": "train", "origin_index": 1},
    ]
    source, output = tmp_path / "prompts.jsonl", tmp_path / "answers.jsonl"
    write_jsonl(source, prompts)
    tokenizer = ToyTokenizer()
    first = generate_teacher_answers(
        prompt_path=source,
        output_path=output,
        tokenizer=tokenizer,
        target=ToyTarget(),
        target_model_name="toy-target",
        batch_size=2,
        max_new_tokens=4,
        device="cpu",
    )
    assert first["newly_generated"] == 2
    assert tokenizer.padding_side == "right"  # restored after generation
    answer_rows = list(read_jsonl(output))
    for row in answer_rows:
        assert row["input_ids"] == format_question(row["question"], tokenizer) + [9, 2]
        assert row["answer_mask"] == [False] * row["prompt_length"] + [True, True]
        assert row["finished_with_eos"]
        assert row["origin_split"] == "train"
    second = generate_teacher_answers(
        prompt_path=source,
        output_path=output,
        tokenizer=tokenizer,
        target=ToyTarget(),
        target_model_name="toy-target",
        batch_size=2,
        max_new_tokens=4,
        device="cpu",
    )
    assert second["previously_generated"] == 2 and second["newly_generated"] == 0
    assert len(list(read_jsonl(output))) == 2
    with pytest.raises(ValueError, match="different teacher"):
        generate_teacher_answers(
            prompt_path=source,
            output_path=output,
            tokenizer=tokenizer,
            target=ToyTarget(),
            target_model_name="other",
            batch_size=2,
            max_new_tokens=4,
            device="cpu",
        )
    assert validate_answer_file(output, tokenizer, expected_model="toy-target")["records"] == 2


def test_eos_cut_preserves_first_eos():
    assert _generated_completion([10, 11, 9, 2, 2], 2, [2]) == [9, 2]
    assert _generated_completion([10, 11, 9, 7], 2, [2]) == [9, 7]


def test_teacher_loader_causal_mask_collator(tmp_path):
    path = tmp_path / "teacher.jsonl"
    write_jsonl(
        path,
        [
            {"input_ids": [1, 4, 6, 2], "answer_mask": [False, False, True, True]},
            {"input_ids": [1, 4, 6], "answer_mask": [False, True, True]},
        ],
    )
    ds = load_teacher_jsonl(path, ToyTokenizer())
    batch = make_collator(0)([ds[0], ds[1]])
    assert batch["input_ids"].tolist() == [[1, 4, 6, 2], [1, 4, 6, 0]]
    assert batch["answer_mask"].tolist() == [[False, False, True, True], [False, True, True, False]]
    assert batch["attention_mask"].tolist() == [[1, 1, 1, 1], [1, 1, 1, 0]]


def test_loader_right_truncates_without_training_on_prompt(tmp_path):
    path = tmp_path / "teacher.jsonl"
    write_jsonl(path, [{"input_ids": [1, 3, 5, 7, 9, 2], "answer_mask": [False, False, True, True, True, True]}])
    ds = load_teacher_jsonl(path, ToyTokenizer(), max_length=4)
    assert ds[0]["input_ids"].tolist() == [1, 3, 5, 7]
    assert ds[0]["answer_mask"].tolist() == [False, False, True, True]


@pytest.mark.parametrize(
    "ids,mask",
    [
        ([1, 2], [False]),
        ([1, 2], [True, True]),
        ([1, 2, 3, 4], [False, True, False, True]),
        ([1, 40], [False, True]),
        ([1, 2], [False, False]),
    ],
)
def test_loader_rejects_bad_rows(ids, mask, tmp_path):
    path = tmp_path / "bad.jsonl"
    write_jsonl(path, [{"input_ids": ids, "answer_mask": mask}])
    with pytest.raises(ValueError):
        load_teacher_jsonl(path, ToyTokenizer())


def test_duplicate_ids_rejected_in_validation(tmp_path):
    path = tmp_path / "bad.jsonl"
    row = {"id": "id", "input_ids": [1, 4], "answer_mask": [False, True]}
    write_jsonl(path, [row, row])
    with pytest.raises(ValueError, match="duplicate ID"):
        validate_answer_file(path, ToyTokenizer())


def test_vocab_length_cached_once_across_multiple_records_and_validation(tmp_path):
    class CountingTokenizer(ToyTokenizer):
        calls = 0

        def __len__(self):
            self.calls += 1
            return super().__len__()

    tokenizer = CountingTokenizer()
    path = tmp_path / "cached.jsonl"
    rows = [{"id": str(i), "input_ids": [1, 4, 6, 2], "answer_mask": [False, False, True, True]} for i in range(10)]
    write_jsonl(path, rows)
    assert validate_answer_file(path, tokenizer)["records"] == 10
    assert len(load_teacher_jsonl(path, tokenizer)) == 10
    assert tokenizer.calls == 1
    rows[-1]["input_ids"][-1] = 32
    write_jsonl(path, rows)
    with pytest.raises(ValueError, match="outside tokenizer vocabulary"):
        validate_answer_file(path, tokenizer)
    assert tokenizer.calls == 1
