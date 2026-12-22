import json

import pytest

from src.analysis import analyze, load_jsonl, synthetic_rows, token_category


@pytest.mark.parametrize(
    ("token", "category"),
    [
        (" 42", "numbers"),
        ("+", "operators"),
        (" answer", "words"),
        (".", "formatting"),
        ("\n", "whitespace"),
        ("", "other"),
    ],
)
def test_token_categories(token, category):
    assert token_category(token) == category


def test_discarded_proposals_are_not_counted_as_rejections():
    rows = [
        r
        for r in synthetic_rows()
        if r["method"] == "kd"
        and r["seed"] == 0
        and r["mode"] == "greedy"
        and r["gamma"] == 4
        and r["phase"] == "after"
    ]
    result = analyze(rows)
    metric = result["seed_metrics"][0]
    evaluated = [r for r in rows if r["status"] != "discarded"]
    expected = sum(r["status"] == "accepted" for r in evaluated) / len(evaluated)
    assert metric["acceptance_rate"] == pytest.approx(expected)
    assert metric["discarded_proposals"] == sum(r["status"] == "discarded" for r in rows)


def test_rejection_category_denominator_is_evaluated_tokens_only():
    rows = [
        r
        for r in synthetic_rows()
        if r["method"] == "tv"
        and r["seed"] == 1
        and r["mode"] == "sampling"
        and r["gamma"] == 4
        and r["phase"] == "after"
    ]
    category_rows = analyze(rows)["rejection_by_category"]
    assert sum(r["evaluated_proposals"] for r in category_rows) == sum(r["status"] != "discarded" for r in rows)


def test_schema_validation_reports_missing_fields(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text(json.dumps({"method": "kd"}) + "\n")
    with pytest.raises(ValueError, match="missing fields"):
        load_jsonl(path)
