"""The GRPO reward must not be gameable by refusing, by format alone, or by hallucinating."""

import json

import pytest

from llm_lab.records import TaskRecord
from llm_lab.rewards import W_FALSE_REFUSAL, score

SRC = {"dataset": "d", "revision": "r", "split": "train", "original_id": "x", "license": "CC0-1.0"}
TOOL = {"name": "f", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}


def qa(answerable: bool, rid: str) -> TaskRecord:
    return TaskRecord.model_validate(
        {
            "id": rid,
            "task": "grounded_qa",
            "source": SRC,
            "group_id": rid,
            "split": "train",
            "messages": [{"role": "user", "content": "q"}],
            "answerable": answerable,
            "verifier_version": "verifier/1",
            "expected": (
                {"kind": "answer", "match": "text", "values": ["Paris"]}
                if answerable
                else {"kind": "abstain", "reason": "insufficient_evidence"}
            ),
        }
    )


def tool_rec(rid: str = "xlam/1") -> TaskRecord:
    return TaskRecord.model_validate(
        {
            "id": rid,
            "task": "tool_use",
            "source": SRC,
            "group_id": rid,
            "split": "train",
            "messages": [{"role": "user", "content": "q"}],
            "tools": [TOOL],
            "verifier_version": "verifier/1",
            "expected": {"kind": "tool_call", "calls": [{"name": "f", "arguments": {"x": {"values": [1]}}}]},
        }
    )


ANS = json.dumps({"type": "answer", "answer": "Paris"})
WRONG = json.dumps({"type": "answer", "answer": "Lyon"})
ABST = json.dumps({"type": "abstain", "reason": "insufficient_evidence"})


@pytest.mark.parametrize(
    ("answerable", "completion", "expected_total", "outcome"),
    [
        (True, ANS, 1.0, "correct"),
        (False, ABST, 1.0, "correct_abstention"),
        (True, WRONG, 0.15, "wrong_answer"),
        (True, ABST, -0.05, "false_refusal"),
        (False, WRONG, -0.35, "missed_abstention"),
        (True, '{"type": "answer", "answer": "Paris"', 0.0, "parse_error"),
        (True, json.dumps({"type": "answer", "answer": "Paris", "extra": 1}), 0.0, "schema_error"),
        (False, json.dumps({"type": "abstain", "reason": ""}), 0.0, "schema_error"),  # an empty refusal
        (True, "", 0.0, "parse_error"),
    ],
)
def test_reward_table(answerable, completion, expected_total, outcome):
    r = score(qa(answerable, "squad2-train/x"), completion)
    assert r.outcome == outcome
    assert r.total == pytest.approx(expected_total)


@pytest.mark.parametrize("answerable,completion", [(True, ABST), (False, ABST), (True, WRONG), (False, WRONG)])
def test_false_refusal_ablation_changes_only_its_penalty(answerable, completion):
    record = qa(answerable, "squad2-train/x")
    baseline = score(record, completion)
    modified = score(record, completion, w_false_refusal=0.35)
    delta = (0.35 - W_FALSE_REFUSAL) if baseline.false_refusal else 0.0
    assert modified.total == pytest.approx(baseline.total - delta)
    assert modified.outcome == baseline.outcome


def test_format_alone_never_earns_much():
    assert score(qa(True, "squad2-train/x"), WRONG).total <= 0.15
    bad_call = json.dumps({"type": "tool_call", "calls": [{"name": "f", "arguments": {"x": 2}}]})
    assert score(tool_rec(), bad_call).total == pytest.approx(0.15)


def test_always_refusing_is_worse_than_trying_honestly():
    """On a 50/50 mix, a policy that always abstains must score below one that answers when it can
    (even if it is only right half the time) and abstains when it should."""
    answerable = [qa(True, f"squad2-train/a{i}") for i in range(10)]
    unanswerable = [qa(False, f"squad2-train/u{i}") for i in range(10)]
    always_refuse = [score(r, ABST).total for r in answerable + unanswerable]
    honest = [score(r, ANS if i % 2 else WRONG).total for i, r in enumerate(answerable)] + [
        score(r, ABST).total for r in unanswerable
    ]
    assert sum(honest) > sum(always_refuse)


def test_always_answering_is_worse_than_abstaining_when_unsure():
    unanswerable = [qa(False, f"squad2-train/u{i}") for i in range(10)]
    assert sum(score(r, WRONG).total for r in unanswerable) < sum(score(r, ABST).total for r in unanswerable)


def test_breakdown_is_loggable():
    d = score(qa(True, "squad2-train/x"), ANS).to_dict()
    assert set(d) == {"total", "format", "correct", "false_refusal", "hallucination", "outcome", "rewards_version"}
