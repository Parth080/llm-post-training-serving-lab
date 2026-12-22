"""Train/test separation guarantees, on synthetic records."""

import pytest

from llm_lab.data import splits
from llm_lab.data.sources import SOURCE_BY_KEY
from llm_lab.records import TaskRecord


def rec(source_key: str, local_id: str, prompt: str, group: str | None = None, task: str = "math") -> TaskRecord:
    src = SOURCE_BY_KEY[source_key]
    return TaskRecord.model_validate(
        {
            "id": f"{source_key}/{local_id}",
            "task": task,
            "source": {
                "dataset": src.repo_id,
                "revision": src.revision,
                "split": src.original_split,
                "original_id": local_id,
                "license": src.license,
            },
            "group_id": group or f"{source_key}:{local_id}",
            "messages": [{"role": "user", "content": prompt}],
            "expected": {"kind": "answer", "match": "numeric", "values": ["1"]},
            "verifier_version": "verifier/1",
        }
    )


SEED = 7
FRACTIONS = {"gsm8k-train": 0.5}


def test_eval_only_sources_never_reach_training():
    recs = [rec("gsm8k-test", f"{i:03d}", f"test question {i}") for i in range(200)]
    recs.append(rec("mmlu-test", "000", "regression question", task="regression"))
    out = splits.assign_splits(recs, seed=SEED, validation_fraction={"gsm8k-test": 0.99})
    assert {r.split for r in out if r.id.startswith("gsm8k-test")} == {"test"}
    assert {r.split for r in out if r.id.startswith("mmlu-test")} == {"regression"}


def test_groups_stay_together_and_split_is_deterministic():
    recs = [rec("gsm8k-train", f"{i:03d}", f"question {i}", group=f"g{i // 4}") for i in range(400)]
    a = splits.assign_splits(recs, seed=SEED, validation_fraction=FRACTIONS)
    b = splits.assign_splits(recs, seed=SEED, validation_fraction=FRACTIONS)
    assert [r.split for r in a] == [r.split for r in b]
    by_group: dict[str, set] = {}
    for r in a:
        by_group.setdefault(r.group_id, set()).add(r.split)
    assert all(len(s) == 1 for s in by_group.values())
    assert {r.split for r in a} == {"train", "validation"}
    splits.check_integrity(a)


def test_integrity_rejects_spanning_groups_duplicates_and_eval_in_train():
    r1 = rec("gsm8k-train", "001", "q1", group="g").model_copy(update={"split": "train"})
    r2 = rec("gsm8k-train", "002", "q2", group="g").model_copy(update={"split": "validation"})
    with pytest.raises(splits.SplitIntegrityError, match="span"):
        splits.check_integrity([r1, r2])
    with pytest.raises(splits.SplitIntegrityError, match="duplicate"):
        splits.check_integrity([r1, r1])
    leaked = rec("gsm8k-test", "001", "q").model_copy(update={"split": "train"})
    with pytest.raises(splits.SplitIntegrityError, match="eval_only"):
        splits.check_integrity([leaked])


def test_contamination_is_removed_and_reported():
    test_q = "Janet has three ducks that lay sixteen eggs every single day and she sells the rest at the market"
    records = [
        rec("gsm8k-test", "001", test_q).model_copy(update={"split": "test"}),
        # exact duplicate, modulo case and punctuation
        rec("gsm8k-train", "001", test_q.upper() + "!!").model_copy(update={"split": "train"}),
        # shares a 13-word run inside a longer prompt
        rec("gsm8k-train", "002", "Story: " + test_q + ". How many eggs?").model_copy(update={"split": "validation"}),
        # short overlap only (< 13 words): kept
        rec("gsm8k-train", "003", "Janet has three ducks. How many legs?").model_copy(update={"split": "train"}),
    ]
    kept, report = splits.remove_contamination(records, ngram_n=13)
    assert [r.id for r in kept] == ["gsm8k-test/001", "gsm8k-train/003"]
    assert report.dropped == {
        "gsm8k-train/001": "exact_duplicate_of_eval_prompt",
        "gsm8k-train/002": "shares_13gram_with_eval_prompt",
    }


def test_eval_items_are_never_dropped():
    q = "the same question text appears in two different test sets and that is allowed here fine"
    records = [
        rec("gsm8k-test", "001", q).model_copy(update={"split": "test"}),
        rec("mmlu-test", "001", q, task="regression").model_copy(update={"split": "regression"}),
    ]
    kept, report = splits.remove_contamination(records)
    assert len(kept) == 2 and not report.dropped
