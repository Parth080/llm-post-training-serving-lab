import json

import pytest

from llm_lab.dpo_pairs import pairs_for_record, select_balanced
from llm_lab.records import TaskRecord
from llm_lab.verify import ModelOutput, verify

SRC = {"dataset": "d", "revision": "r", "split": "train", "original_id": "x", "license": "CC0-1.0"}


def qa(rid="squad2-train/a", answerable=True, split="train"):
    expected = (
        {"kind": "answer", "match": "text", "values": ["Paris"]}
        if answerable
        else {"kind": "abstain", "reason": "insufficient_evidence"}
    )
    reference = (
        {"type": "answer", "answer": "Paris"} if answerable else {"type": "abstain", "reason": "insufficient_evidence"}
    )
    return TaskRecord.model_validate(
        {
            "id": rid,
            "task": "grounded_qa",
            "source": SRC,
            "group_id": rid,
            "split": split,
            "messages": [{"role": "user", "content": "Context: ...\nQuestion: ?"}],
            "expected": expected,
            "answerable": answerable,
            "verifier_version": "verifier/1",
            "reference": reference,
        }
    )


ANS = json.dumps({"type": "answer", "answer": "Paris"})
WRONG = json.dumps({"type": "answer", "answer": "Lyon"})
ABST = json.dumps({"type": "abstain", "reason": "insufficient_evidence"})
BROKEN = '{"type": "answer", "answer": "Paris"'


def test_chosen_is_a_correct_policy_sample_and_rejections_are_labelled():
    pairs = pairs_for_record(qa(), [WRONG, ANS, BROKEN, ABST], seed=1, max_pairs=4, synthetic=False)
    assert {p.chosen for p in pairs} == {ANS}
    assert all(p.chosen_source == "policy" and p.chosen_sample == 1 for p in pairs)
    cats = {p.rejected_category: p for p in pairs}
    assert set(cats) == {"semantics", "syntax", "false_refusal"}
    assert cats["semantics"].rejected == WRONG and cats["semantics"].rejected_outcome == "wrong_answer"
    assert cats["syntax"].rejected_detail == "invalid_json"
    assert cats["false_refusal"].rejected == ABST


def test_hallucination_on_unanswerable_is_missed_abstention():
    pairs = pairs_for_record(qa(answerable=False), [WRONG, ABST], seed=1, max_pairs=4, synthetic=False)
    assert [(p.rejected_category, p.rejected, p.chosen) for p in pairs] == [("missed_abstention", WRONG, ABST)]


def test_reference_is_used_when_no_sample_is_correct():
    pairs = pairs_for_record(qa(), [WRONG, WRONG], seed=1, synthetic=False)
    assert pairs[0].chosen_source == "reference" and pairs[0].chosen_sample is None
    assert verify(qa(), ModelOutput(pairs[0].chosen)).correct


def test_synthetic_rejections_are_marked_and_really_wrong():
    pairs = pairs_for_record(qa(), [ANS, ANS], seed=1, max_pairs=4, synthetic=True)
    assert {p.rejected_category for p in pairs} == {"false_refusal", "syntax"}
    for p in pairs:
        assert p.rejected_source == "synthetic"
        assert not verify(qa(), ModelOutput(p.rejected)).correct


def test_no_synthetic_false_refusal_for_unanswerable_prompts():
    pairs = pairs_for_record(qa(answerable=False), [ABST], seed=1, max_pairs=4, synthetic=True)
    assert {p.rejected_category for p in pairs} == {"syntax"}


def test_eval_split_records_are_refused():
    with pytest.raises(ValueError, match="train split"):
        pairs_for_record(qa(rid="squad2-dev/a", split="test"), [ANS], seed=1)


def test_policy_rejections_come_before_synthetic_and_caps_hold():
    pairs = pairs_for_record(qa(), [ANS, WRONG], seed=1, max_pairs=1, synthetic=True)
    assert len(pairs) == 1 and pairs[0].rejected_source == "policy"
    many = []
    for i in range(10):
        many += pairs_for_record(qa(rid=f"squad2-train/{i}"), [ANS, WRONG, ABST], seed=1, max_pairs=3)
    keep, summary = select_balanced(many, {"semantics": 3, "false_refusal": 2, "syntax": 0}, seed=1)
    assert summary["by_category"] == {"semantics": 3, "false_refusal": 2}
    assert summary["by_category_and_source"]["false_refusal|policy"] == 2
    assert keep == select_balanced(many, {"semantics": 3, "false_refusal": 2, "syntax": 0}, seed=1)[0]


def test_direction_balance_equalises_per_task_and_gate_enforces_it():
    from llm_lab.dpo_pairs import assert_direction_balanced, balance_abstain_direction, direction_counts

    pairs = []
    for i in range(6):  # unanswerable: abstain preferred
        pairs += pairs_for_record(
            qa(rid=f"squad2-train/u{i}", answerable=False), [WRONG, ABST], seed=1, synthetic=False
        )
    for i in range(2):  # answerable: answering preferred over abstaining
        pairs += pairs_for_record(qa(rid=f"squad2-train/a{i}"), [ANS, ABST], seed=1, synthetic=False)
    for i in range(3):  # answerable: wrong answer, no abstain involved
        pairs += pairs_for_record(qa(rid=f"squad2-train/w{i}"), [ANS, WRONG], seed=1, synthetic=False)
    assert direction_counts(pairs)["grounded_qa"] == {"chosen": 6, "rejected": 2, "none": 3}
    with pytest.raises(ValueError, match="imbalanced"):
        assert_direction_balanced(pairs)
    kept, report = balance_abstain_direction(pairs, seed=1)
    assert report["after"]["grounded_qa"] == {"chosen": 2, "rejected": 2, "none": 3}
    assert_direction_balanced(kept)


def test_syntax_pairs_with_abstain_chosen_are_dropped():
    from llm_lab.dpo_pairs import balance_abstain_direction

    pairs = pairs_for_record(qa(answerable=False), [ABST], seed=1, synthetic=True)  # synthetic syntax, chosen=abstain
    assert [p.rejected_category for p in pairs] == ["syntax"]
    kept, report = balance_abstain_direction(pairs, seed=1)
    assert kept == [] and report["dropped_syntax_with_abstain_chosen"] == 1


@pytest.mark.parametrize(
    ("text", "is_abstain"),
    [
        (ABST, True),
        ('{"type":"abstain","reason":"insufficient_evidence"}', True),  # compact separators
        ('  {\n  "type" : "abstain", "reason": "no_suitable_tool"}', True),
        ('{"reason": "insufficient_evidence", "type": "abstain"}', True),  # type not first
        ('{"type": "abstain", "reason": "insufficient_evidence"', True),  # cut off: same leading tokens
        (ABST + "\nI hope this helps!", True),
        (ANS, False),
        ('{"type": "answer", "answer": "abstain"}', False),
        ('{"reason": "insufficient_evidence", "type": "abstain"', False),  # unparseable and type not first
        ("I cannot answer that.", False),
    ],
)
def test_is_abstain_reply(text, is_abstain):
    from llm_lab.dpo_pairs import is_abstain_reply

    assert is_abstain_reply(text) is is_abstain


def test_abstain_direction_handles_compact_json():
    from llm_lab.dpo_pairs import abstain_direction

    compact = '{"type":"abstain","reason":"insufficient_evidence"}'
    pairs = pairs_for_record(qa(answerable=False), [WRONG, compact], seed=1, synthetic=False)
    assert [abstain_direction(p) for p in pairs] == ["chosen"]
    pairs = pairs_for_record(qa(), [ANS, compact], seed=1, synthetic=False)
    assert [abstain_direction(p) for p in pairs] == ["rejected"]
