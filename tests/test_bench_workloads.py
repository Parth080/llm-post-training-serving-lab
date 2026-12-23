"""Burst workload: input validation and the short/medium/long rotation."""

from __future__ import annotations

import pytest

from llm_lab.bench import workloads as W
from llm_lab.records import TaskRecord


def math(i: int) -> TaskRecord:
    return TaskRecord.model_validate(
        {
            "id": f"gsm8k-test/{i:05d}",
            "task": "math",
            "source": {"dataset": "gsm8k", "revision": "x", "split": "test", "original_id": str(i), "license": "mit"},
            "group_id": f"m{i}",
            "split": "test",
            "messages": [{"role": "user", "content": "x" * (i + 1)}],
            "expected": {"kind": "answer", "match": "numeric", "values": [1]},
            "verifier_version": "verifier/1",
        }
    )


RECORDS = [math(i) for i in range(12)]
LENGTHS = {r.id: i for i, r in enumerate(RECORDS)}  # ids 0-3 short, 4-7 medium, 8-11 long


def burst(records=RECORDS, adapters=("a",), bursts=2, per_burst=6, lengths=LENGTHS):
    return W.burst(records, list(adapters), bursts, per_burst, 1.0, seed=1, exclude=set(), length_of=lengths)


@pytest.mark.parametrize(("bursts", "per_burst"), [(2, 4), (2, 5), (2, 0), (0, 6), (2, -3)])
def test_burst_rejects_sizes_that_break_the_rotation(bursts, per_burst):
    with pytest.raises(ValueError, match="multiple of 3"):
        burst(bursts=bursts, per_burst=per_burst)


def test_burst_rejects_an_empty_length_third():
    with pytest.raises(ValueError, match="at least 3 eligible records"):
        burst(lengths={RECORDS[0].id: 1, RECORDS[1].id: 2})


def test_burst_rejects_no_adapters():
    with pytest.raises(ValueError, match="adapter"):
        burst(adapters=())


def test_burst_cycles_thirds_without_repeats_until_a_third_runs_out():
    reqs = burst(bursts=2, per_burst=6)  # 4 requests per third, 4 items per third
    thirds = [LENGTHS[q.item_id] // 4 for q in reqs]
    assert thirds == [0, 1, 2] * 4
    assert len({q.item_id for q in reqs}) == 12
