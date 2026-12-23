"""Check the verifier against the synthetic cases defined in the fixture generator."""

import json
from collections import Counter

import pytest
from scripts.make_verifier_fixtures import cases as fixture_cases

from llm_lab.records import TaskRecord
from llm_lab.verify import ModelOutput, verify

CASES = [
    {"case": name, "category": category, "record": record, "output": output, "expect_outcome": outcome}
    for category, name, record, output, outcome in fixture_cases
]
PARSE_FAILS = {"parse_error"}
SCHEMA_FAILS = {"schema_error"}


@pytest.mark.parametrize("case", CASES, ids=[c["case"] for c in CASES])
def test_case_outcome(case, records):
    verdict = verify(records[case["record"]], ModelOutput(**case["output"]))
    assert verdict.outcome == case["expect_outcome"], verdict.to_dict()
    # The three stages stay consistent with the outcome.
    assert verdict.parse_ok == (verdict.outcome not in PARSE_FAILS)
    assert verdict.schema_ok == (verdict.outcome not in PARSE_FAILS | SCHEMA_FAILS)
    assert verdict.correct == (verdict.outcome in {"correct", "correct_abstention"})


def test_case_names_unique():
    names = [c["case"] for c in CASES]
    assert len(names) == len(set(names))


def test_fixture_covers_every_category_and_outcome():
    categories = Counter(c["category"] for c in CASES)
    assert set(categories) == {"valid", "refusal", "incorrect", "malformed", "adversarial"}
    outcomes = {c["expect_outcome"] for c in CASES}
    assert outcomes == {
        "correct",
        "wrong_answer",
        "wrong_tool_call",
        "wrong_kind",
        "correct_abstention",
        "missed_abstention",
        "false_refusal",
        "parse_error",
        "schema_error",
    }


def test_every_record_is_used(records):
    assert {c["record"] for c in CASES} == set(records)


def test_abstention_reason_is_recorded_but_not_graded():
    record = TaskRecord.model_validate(
        {
            "id": "squad2-dev/reason",
            "task": "grounded_qa",
            "source": {"dataset": "d", "revision": "r", "split": "test", "original_id": "x", "license": "CC0-1.0"},
            "group_id": "g",
            "messages": [{"role": "user", "content": "Context: ...\n\nQuestion: ?"}],
            "expected": {"kind": "abstain", "reason": "insufficient_evidence"},
            "answerable": False,
            "verifier_version": "verifier/1",
        }
    )
    right = verify(record, ModelOutput(json.dumps({"type": "abstain", "reason": "insufficient_evidence"})))
    other = verify(record, ModelOutput(json.dumps({"type": "abstain", "reason": "no_suitable_tool"})))
    assert right.outcome == other.outcome == "correct_abstention" and right.correct and other.correct
    assert right.details["reason_matches"] is True and other.details["reason_matches"] is False
