"""Evaluation loop and metrics with a fake generator (no GPU)."""

import json

import pytest

from llm_lab import metrics
from llm_lab.evaluate import Generation, run_eval, select_few_shot
from llm_lab.records import TaskRecord

SRC = {"dataset": "d", "revision": "r", "split": "test", "original_id": "x", "license": "CC0-1.0"}
TOOL = {"name": "f", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}


def rec(rid, task, expected, split="test", answerable=None, tools=None, reference=None):
    return TaskRecord.model_validate(
        {
            "id": rid,
            "task": task,
            "source": SRC,
            "group_id": rid,
            "split": split,
            "messages": [{"role": "user", "content": "q"}],
            "tools": tools or [],
            "expected": expected,
            "answerable": answerable,
            "verifier_version": "verifier/1",
            "reference": reference,
        }
    )


ANS = {"kind": "answer", "match": "text", "values": ["Paris"]}
ABST = {"kind": "abstain", "reason": "insufficient_evidence"}
CALL = {"kind": "tool_call", "calls": [{"name": "f", "arguments": {"x": {"values": [1]}}}]}
RECORDS = [
    rec("squad2-dev/a", "grounded_qa", ANS, answerable=True),
    rec("squad2-dev/b", "grounded_qa", ANS, answerable=True),
    rec("squad2-dev/c", "grounded_qa", ABST, answerable=False),
    rec("squad2-dev/d", "grounded_qa", ABST, answerable=False),
    rec("bfcl-simple/e", "tool_use", CALL, tools=[TOOL]),
    rec("bfcl-simple/f", "tool_use", CALL, tools=[TOOL]),
]
OUTPUTS = [
    '{"type": "answer", "answer": "paris"}',  # correct
    '{"type": "abstain", "reason": "insufficient_evidence"}',  # false refusal
    '{"type": "abstain", "reason": "insufficient_evidence"}',  # correct abstention
    '{"type": "answer", "answer": "Lyon"}',  # missed abstention (hallucination)
    '{"type": "tool_call", "calls": [{"name": "f", "arguments": {"x": 1}}]}',  # correct
    '{"type": "tool_call", "calls": [{"name": "f", "arguments": {"x": 1}',  # truncated -> parse error
]


def fake_generate(batch):
    return [Generation(OUTPUTS[i], "length" if i == 5 else "stop", 10) for i in range(len(batch))]


def test_run_eval_rows_and_metrics():
    rows = run_eval(RECORDS, [[1, 2]] * 6, fake_generate, max_prompt_tokens=100, run_id="r", mode="zero")
    assert [r["outcome"] for r in rows] == [
        "correct",
        "false_refusal",
        "correct_abstention",
        "missed_abstention",
        "correct",
        "parse_error",
    ]
    assert rows[5]["truncated"] is True
    m = metrics.aggregate(rows)["slices"]
    qa = m["task:grounded_qa"]
    assert qa["pass_rate"] == {"value": 0.5, "num": 2, "den": 4}
    assert qa["abstention"]["unanswerable_recall"] == {"value": 0.5, "num": 1, "den": 2}
    assert qa["abstention"]["false_refusal_rate"] == {"value": 0.5, "num": 1, "den": 2}
    assert qa["abstention"]["abstention_precision"] == {"value": 0.5, "num": 1, "den": 2}
    assert qa["squad_f1_answerable"] == 0.5
    tool = m["task:tool_use"]
    assert tool["tool_call_accuracy"] == {"value": 0.5, "num": 1, "den": 2}
    assert tool["parse_ok_rate"]["num"] == 1 and tool["truncated"] == 1  # malformed output stays in denominators
    assert m["all"]["n"] == 6
    assert m["all"]["ece"]["status"] == "unavailable"
    assert json.dumps(metrics.flat_rows(metrics.aggregate(rows)))  # serialisable


def test_too_long_prompts_are_skipped_but_counted():
    rows = run_eval(
        RECORDS[:2],
        [[1] * 5, [1] * 500],
        lambda b: [Generation(OUTPUTS[0], "stop", 3)] * len(b),
        max_prompt_tokens=100,
        run_id="r",
        mode="zero",
    )
    assert [r["outcome"] for r in rows] == ["correct", "skipped"]
    assert metrics.aggregate(rows)["slices"]["all"]["pass_rate"] == {"value": 0.5, "num": 1, "den": 2}


def test_refuses_to_evaluate_on_training_data():
    train_rec = rec("squad2-train/z", "grounded_qa", ANS, split="train", answerable=True)
    with pytest.raises(ValueError, match="train-split"):
        run_eval([train_rec], [[1]], fake_generate, max_prompt_tokens=10, run_id="r", mode="zero")


def test_few_shot_picks_distinct_train_examples():
    ref = {"type": "answer", "answer": 1}
    train = [
        rec(
            f"gsm8k-train/{i}",
            "math",
            {"kind": "answer", "match": "numeric", "values": ["1"]},
            split="train",
            reference=ref,
        )
        for i in range(5)
    ]
    train.append(
        rec(
            "gsm8k-train/val",
            "math",
            {"kind": "answer", "match": "numeric", "values": ["1"]},
            split="validation",
            reference=ref,
        )
    )
    shots = select_few_shot(train, {"math": [{"source": "gsm8k-train", "kind": "answer"}] * 2}, seed=1)
    picked = [r.id for r in shots["math"]]
    assert len(set(picked)) == 2 and "gsm8k-train/val" not in picked
    assert shots == select_few_shot(train, {"math": [{"source": "gsm8k-train", "kind": "answer"}] * 2}, seed=1)
