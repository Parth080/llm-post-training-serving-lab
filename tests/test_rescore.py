"""scripts/rescore_predictions.py: re-scoring must reproduce stored verdicts and flag any drift."""

from __future__ import annotations

import json

from scripts.rescore_predictions import differences, rescore, strict_rows

from llm_lab import metrics


def _row(record_id: str, output: str, outcome: str, correct: bool, kind: str | None) -> dict:
    return {
        "id": record_id,
        "source": record_id.split("/")[0],
        "task": "grounded_qa" if "/qa/" in record_id else "tool_use",
        "expected_kind": "abstain",
        "answerable": False if "/qa/" in record_id else None,
        "output": output,
        "finish_reason": "stop",
        "outcome": outcome,
        "correct": correct,
        "parse_ok": True,
        "schema_ok": True,
        "kind": kind,
        "truncated": False,
        "f1": None,
    }


RIGHT_REASON = json.dumps({"type": "abstain", "reason": "insufficient_evidence"})
WRONG_REASON = json.dumps({"type": "abstain", "reason": "no_suitable_tool"})


def test_rescore_reproduces_stored_rows_and_counts_wrong_reasons(records):
    rows = [
        _row("fx/qa/unanswerable", RIGHT_REASON, "correct_abstention", True, "abstain"),
        _row("fx/qa/unanswerable", WRONG_REASON, "correct_abstention", True, "abstain"),
    ]
    new_rows, wrong_reason = rescore(rows, records)
    assert wrong_reason == 1
    assert differences(rows, new_rows, metrics.aggregate(new_rows)) == []


def test_strict_rows_only_fails_abstentions_with_the_wrong_reason(records):
    rows = [
        _row("fx/qa/unanswerable", RIGHT_REASON, "correct_abstention", True, "abstain"),
        _row("fx/qa/unanswerable", WRONG_REASON, "correct_abstention", True, "abstain"),
    ]
    new_rows, _ = rescore(rows, records)
    assert [r["correct"] for r in strict_rows(new_rows)] == [True, False]
    assert [r["correct"] for r in new_rows] == [True, True]  # the main metric is unchanged


def test_differences_flags_changed_verdicts_and_metrics(records):
    rows = [_row("fx/qa/unanswerable", RIGHT_REASON, "correct_abstention", True, "abstain")]
    new_rows, _ = rescore(rows, records)
    tampered = [{**rows[0], "correct": False}]
    problems = differences(tampered, new_rows, metrics.aggregate(tampered))
    assert any("correct" in p for p in problems)
    assert "recomputed metrics differ from metrics.json" in problems
    assert differences(rows, new_rows, None) == ["metrics.json missing, so the metrics cannot be compared"]
