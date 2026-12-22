import pytest
from pydantic import ValidationError

from llm_lab.records import TaskRecord

BASE = {
    "id": "fx/test/one",
    "task": "math",
    "source": {"dataset": "d", "revision": "r", "split": "test", "original_id": "1", "license": "CC0-1.0"},
    "group_id": "g",
    "messages": [{"role": "user", "content": "1+1?"}],
    "expected": {"kind": "answer", "match": "numeric", "values": ["2"]},
    "verifier_version": "verifier/1",
}


def make(**overrides):
    return TaskRecord.model_validate({**BASE, **overrides})


def test_valid_record_round_trips():
    r = make()
    assert TaskRecord.model_validate_json(r.model_dump_json()) == r


@pytest.mark.parametrize(
    "overrides",
    [
        {"id": "Has Spaces"},
        {"extra_field": 1},
        {"messages": []},
        {"messages": [{"role": "assistant", "content": "hi"}]},
        {"expected": {"kind": "answer", "match": "numeric", "values": []}},
        {"expected": {"kind": "abstain", "reason": "dont_feel_like_it"}},
        {"task": "tool_use"},  # tool_use without tools, expecting an answer
        {"task": "grounded_qa"},  # answerable not set
        {"answerable": False},  # says unanswerable but expects an answer
        {"answerable": True, "expected": {"kind": "abstain", "reason": "insufficient_evidence"}},
        {
            "task": "tool_use",
            "tools": [{"name": "a", "parameters": {}}],
            "expected": {"kind": "tool_call", "calls": [{"name": "b", "arguments": {}}]},
        },  # undeclared tool
    ],
)
def test_invalid_records_are_rejected(overrides):
    with pytest.raises(ValidationError):
        make(**overrides)


def test_records_are_immutable():
    with pytest.raises(ValidationError):
        make().id = "other"


def test_tool_use_with_no_tools_may_expect_abstention():
    r = make(task="tool_use", expected={"kind": "abstain", "reason": "no_suitable_tool"})
    assert r.tools == []
