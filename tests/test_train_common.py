import pytest

from llm_lab.records import TaskRecord
from llm_lab.train_common import (
    COMPLETE,
    identity,
    latest_complete_local,
    latest_complete_on_hub,
    same_run,
    sample_mixture,
    stratum,
)

SRC = {"dataset": "d", "revision": "r", "split": "train", "original_id": "x", "license": "CC0-1.0"}


def rec(rid, split="train", answerable=None, kind="answer", reference=True):
    expected = (
        {"kind": "abstain", "reason": "insufficient_evidence"}
        if kind == "abstain"
        else {"kind": "answer", "match": "text", "values": ["a"]}
    )
    ref = (
        {"type": "abstain", "reason": "insufficient_evidence"}
        if kind == "abstain"
        else {"type": "answer", "answer": "a"}
    )
    return TaskRecord.model_validate(
        {
            "id": rid,
            "task": "grounded_qa" if answerable is not None else "math",
            "source": SRC,
            "group_id": rid,
            "split": split,
            "messages": [{"role": "user", "content": "q"}],
            "expected": expected,
            "answerable": answerable,
            "verifier_version": "verifier/1",
            "reference": ref if reference else None,
        }
    )


def pool():
    recs = [rec(f"squad2-train/a{i}", answerable=True) for i in range(10)]
    recs += [rec(f"squad2-train/u{i}", answerable=False, kind="abstain") for i in range(10)]
    recs += [rec(f"squad2-train/v{i}", split="validation", answerable=True) for i in range(5)]
    recs += [rec("squad2-train/noref", answerable=True, reference=False)]
    return recs


def test_stratum_names():
    assert stratum(rec("squad2-train/a", answerable=False, kind="abstain")) == "squad2-train:unanswerable"
    assert stratum(rec("gsm8k-train/1")) == "gsm8k-train:answer"


def test_sample_mixture_is_deterministic_split_pure_and_counted():
    mix = {"squad2-train:answerable": 4, "squad2-train:unanswerable": 3}
    a, counts = sample_mixture(pool(), mix, seed=1, split="train")
    b, _ = sample_mixture(pool(), mix, seed=1, split="train")
    assert [r.id for r in a] == [r.id for r in b]
    assert counts == mix and len(a) == 7
    assert all(r.split == "train" and r.reference is not None for r in a)
    c, _ = sample_mixture(pool(), mix, seed=2, split="train")
    assert [r.id for r in a] != [r.id for r in c]


def test_sample_mixture_refuses_to_oversample():
    with pytest.raises(ValueError, match="only 10 available"):
        sample_mixture(pool(), {"squad2-train:answerable": 11}, seed=1, split="train")


SUMMARY = {"version": "data-v1", "outputs": {"train": {"manifest_sha256": "t"}, "validation": {"manifest_sha256": "v"}}}


def test_identity_guards_config_and_data_not_code():
    base = identity({"lr": 1}, SUMMARY, "sha1")
    assert same_run(base, identity({"lr": 1}, SUMMARY, "sha2"))  # code change alone: resumable
    assert not same_run(base, identity({"lr": 2}, SUMMARY, "sha1"))
    other = {**SUMMARY, "outputs": {**SUMMARY["outputs"], "train": {"manifest_sha256": "changed"}}}
    assert not same_run(base, identity({"lr": 1}, other, "sha1"))


def test_latest_complete_checkpoint_on_hub_ignores_unmarked():
    files = [
        "checkpoints/run/checkpoint-3/adapter_model.safetensors",
        f"checkpoints/run/checkpoint-3/{COMPLETE}",
        "checkpoints/run/checkpoint-6/adapter_model.safetensors",  # upload interrupted: no marker
        f"checkpoints/other/checkpoint-9/{COMPLETE}",
    ]
    assert latest_complete_on_hub(files, "run") == "checkpoints/run/checkpoint-3"
    assert latest_complete_on_hub(files, "missing") is None


def test_latest_complete_local(tmp_path):
    for step, marked in [(3, True), (6, True), (9, False)]:
        d = tmp_path / f"checkpoint-{step}"
        d.mkdir()
        if marked:
            (d / COMPLETE).write_text("x")
    assert latest_complete_local(tmp_path).name == "checkpoint-6"
