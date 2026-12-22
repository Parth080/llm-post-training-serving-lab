"""Serving benchmark: manifests are deterministic and fair, stats are right, the schema matches the contract."""

from __future__ import annotations

import json

import pytest

from llm_lab.bench import workloads as W
from llm_lab.bench.stats import percentile, summarize, tpot
from llm_lab.contract import check_shape, json_schema
from llm_lab.records import TaskRecord

ADAPTERS = ["a1", "a2", "a3"]


def squad(i: int, passage: int, answerable: bool = True) -> TaskRecord:
    return TaskRecord.model_validate(
        {
            "id": f"squad2-dev/q{i:03d}",
            "task": "grounded_qa",
            "source": {
                "dataset": "squad_v2",
                "revision": "x",
                "split": "validation",
                "original_id": f"q{i}",
                "license": "cc-by-sa-4.0",
            },
            "group_id": f"g{passage}",
            "split": "test",
            "messages": [{"role": "user", "content": f"Context:\npassage {passage} text\n\nQuestion: q{i}?"}],
            "expected": {"kind": "answer", "match": "text", "values": ["x"]}
            if answerable
            else {"kind": "abstain", "reason": "insufficient_evidence"},
            "answerable": answerable,
            "verifier_version": "verifier/1",
        }
    )


def math(i: int) -> TaskRecord:
    return TaskRecord.model_validate(
        {
            "id": f"gsm8k-test/{i:05d}",
            "task": "math",
            "source": {"dataset": "gsm8k", "revision": "x", "split": "test", "original_id": str(i), "license": "mit"},
            "group_id": f"m{i}",
            "split": "test",
            "messages": [{"role": "user", "content": f"What is {i} + 1?"}],
            "expected": {"kind": "answer", "match": "numeric", "values": [i + 1]},
            "verifier_version": "verifier/1",
        }
    )


@pytest.fixture
def records() -> list[TaskRecord]:
    rs = [squad(i, passage=i // 5, answerable=i % 2 == 0) for i in range(40)]  # 8 passages x 5 questions
    rs += [squad(100 + i, passage=50 + i) for i in range(6)]  # single-question passages
    rs += [math(i) for i in range(30)]
    return rs


def test_manifests_are_deterministic(records):
    a = W.quality(records, ["base", *ADAPTERS], 4, seed=1) + W.shared_prefix(records, ADAPTERS, 4, None, seed=1)
    b = W.quality(records, ["base", *ADAPTERS], 4, seed=1) + W.shared_prefix(records, ADAPTERS, 4, None, seed=1)
    assert W.manifest_digest(a) == W.manifest_digest(b)
    c = W.quality(records, ["base", *ADAPTERS], 4, seed=2)
    assert W.manifest_digest(c) != W.manifest_digest(a[: len(c)])


def test_quality_is_stratified_and_identical_per_model(records):
    reqs = W.quality(records, ["base", *ADAPTERS], 4, seed=1)
    per_model = {m: sorted(q.item_id for q in reqs if q.model == m) for m in ["base", *ADAPTERS]}
    assert len({tuple(v) for v in per_model.values()}) == 1  # every model sees the same items
    buckets = {}
    for i in per_model["base"]:
        rec = next(r for r in records if r.id == i)
        buckets[W.bucket(rec)] = buckets.get(W.bucket(rec), 0) + 1
    assert buckets == {"squad2-dev-answerable": 4, "squad2-dev-unanswerable": 4, "gsm8k-test": 4}


def test_shared_prefix_keeps_a_passage_on_one_adapter_and_contiguous(records):
    reqs = W.shared_prefix(records, ADAPTERS, min_questions=4, max_groups=None, seed=1)
    assert len(reqs) == 40  # 8 passages x 5 questions; single-question passages excluded
    groups = [q.group for q in reqs]
    seen, prev = set(), None
    for g in groups:  # each group appears as one contiguous run
        if g != prev:
            assert g not in seen
            seen.add(g)
        prev = g
    for g in seen:
        qs = [q for q in reqs if q.group == g]
        assert len({q.model for q in qs}) == 1
        assert [q.first_in_group for q in qs] == [True] + [False] * (len(qs) - 1)
        assert len({W.passage_of(next(r for r in records if r.id == q.item_id)) for q in qs}) == 1


def test_json_paired_pairs_free_and_constrained_on_same_prompt(records):
    reqs = W.json_paired(records, ADAPTERS, n=10, seed=1, exclude=set())
    assert len(reqs) == 20
    by_item = {}
    for q in reqs:
        by_item.setdefault(q.item_id, []).append(q)
    assert all(sorted(q.constrained for q in qs) == [False, True] for qs in by_item.values())
    assert all(len({q.model for q in qs}) == 1 for qs in by_item.values())


def test_json_paired_and_burst_respect_exclusions(records):
    excl = {r.id for r in records[:20]}
    assert not {q.item_id for q in W.json_paired(records, ADAPTERS, 10, 1, excl)} & excl
    lengths = {r.id: len(r.messages[-1].content) for r in records}
    b = W.burst(records, ADAPTERS, bursts=3, per_burst=6, gap_s=10, seed=1, exclude=excl, length_of=lengths)
    assert not {q.item_id for q in b} & excl
    assert sorted({q.arrival_s for q in b}) == [0.0, 10.0, 20.0]
    assert len(b) == 18


def test_percentile_nearest_rank():
    xs = list(range(1, 101))
    assert percentile(xs, 50) == 50
    assert percentile(xs, 95) == 95
    assert percentile(xs, 99) == 99
    assert percentile([3.0], 99) == 3.0
    assert percentile([], 50) is None


def test_tpot_and_summary_count_every_failure():
    assert tpot(1.0, 0.1, 10) == pytest.approx(0.1)
    assert tpot(1.0, 0.1, 1) is None
    rows = [
        {
            "status": "ok",
            "t_send": 0.0,
            "t_done": 1.0,
            "ttft_s": 0.1,
            "e2e_s": 1.0,
            "output_tokens": 10,
            "correct": True,
            "parse_ok": True,
            "finish_reason": "stop",
        },
        {
            "status": "ok",
            "t_send": 0.5,
            "t_done": 2.0,
            "ttft_s": 0.2,
            "e2e_s": 1.5,
            "output_tokens": 20,
            "correct": False,
            "parse_ok": True,
            "finish_reason": "length",
        },
        {"status": "error", "t_send": 0.6, "t_done": 0.7},
        {"status": "timeout", "t_send": 0.7, "t_done": 2.0},
    ]
    s = summarize(rows)
    assert (s["requests"], s["ok"], s["errors"], s["timeouts"], s["truncated"]) == (4, 2, 1, 1, 1)
    assert s["window_s"] == 2.0
    assert s["output_tokens_per_s"] == 15.0
    assert s["correct_rate"] == 0.5


def _valid(instance, schema) -> bool:
    """A small JSON-Schema subset check (anyOf/const/enum/type/required/additionalProperties/items/minItems)."""
    if "anyOf" in schema:
        return any(_valid(instance, s) for s in schema["anyOf"])
    if "const" in schema and instance != schema["const"]:
        return False
    if "enum" in schema and instance not in schema["enum"]:
        return False
    t = schema.get("type")
    types = t if isinstance(t, list) else [t] if t else []
    pymap = {"object": dict, "array": list, "string": str, "number": (int, float)}
    if types and not any(isinstance(instance, pymap[x]) and not isinstance(instance, bool) for x in types):
        return False
    if isinstance(instance, dict):
        props = schema.get("properties", {})
        if not set(schema.get("required", [])) <= instance.keys():
            return False
        if schema.get("additionalProperties") is False and not instance.keys() <= props.keys():
            return False
        return all(_valid(v, props[k]) for k, v in instance.items() if k in props)
    if isinstance(instance, list):
        return len(instance) >= schema.get("minItems", 0) and all(_valid(x, schema.get("items", {})) for x in instance)
    return True


@pytest.mark.parametrize(
    "obj",
    [
        {"type": "tool_call", "calls": [{"name": "f", "arguments": {"x": 1}}]},
        {"type": "answer", "reasoning": "r", "answer": 42},
        {"type": "answer", "answer": "Paris", "confidence": 0.9},
        {"type": "abstain", "reason": "insufficient_evidence"},
        {"type": "abstain", "reason": "no_suitable_tool", "confidence": 0.5},
    ],
)
def test_schema_accepts_every_valid_contract_reply(obj):
    assert check_shape(obj)[1] == []
    assert _valid(obj, json_schema())


@pytest.mark.parametrize(
    "obj",
    [
        {"type": "abstain", "reason": "dunno"},
        {"type": "answer"},
        {"type": "tool_call", "calls": []},
        {"type": "answer", "answer": "x", "extra": 1},
        {"type": "tool_call", "calls": [{"name": "f"}]},
        {"type": "other"},
    ],
)
def test_schema_rejects_shapes_the_contract_rejects(obj):
    assert check_shape(obj)[1] != []
    assert not _valid(obj, json_schema())


def test_schema_is_json_serialisable():
    json.dumps(json_schema())
