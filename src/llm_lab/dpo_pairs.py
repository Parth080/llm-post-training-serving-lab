"""DPO preference pairs from sampled policy replies (version `dpo-pairs/1`).

For each training prompt the SFT policy is sampled several times, and every sample is
graded by the verifier. A pair joins a chosen and a rejected reply to the same prompt:

- chosen: a sample the verifier scores correct. If no sample is correct, the record's
  verified reference reply is used instead (`chosen_source = "reference"`).
- rejected: a sample the verifier scores wrong, labelled by why it failed:
    syntax            broken JSON, or JSON that breaks the contract or tool schema
    semantics         wrong answer, wrong tool call, or wrong reply type
    missed_abstention answered or called a tool where the right reply is to abstain
    false_refusal     abstained where an answer or call was possible
  Optionally, synthetic rejections cover a category the policy never produced for a
  prompt: an abstention on an answerable prompt (false_refusal), or the chosen reply
  with trailing prose (syntax). These are marked `rejected_source = "synthetic"`.

Every pair records its provenance (sources, sample index, verifier outcome and
detail), so a reader can tell policy behaviour from constructed contrasts.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from dataclasses import asdict, dataclass

from llm_lab.prompts import reply_text
from llm_lab.records import TaskRecord
from llm_lab.verify import ModelOutput, Verdict, verify
from llm_lab.verify.parse import parse_strict

PAIRS_VERSION = "dpo-pairs/1"

CATEGORY = {
    "parse_error": "syntax",
    "schema_error": "syntax",
    "wrong_answer": "semantics",
    "wrong_tool_call": "semantics",
    "wrong_kind": "semantics",
    "missed_abstention": "missed_abstention",
    "false_refusal": "false_refusal",
}
CATEGORIES = ("syntax", "semantics", "missed_abstention", "false_refusal")


@dataclass(frozen=True)
class Pair:
    record_id: str
    task: str
    chosen: str
    rejected: str
    chosen_source: str  # "policy" | "reference"
    rejected_source: str  # "policy" | "synthetic"
    rejected_category: str
    rejected_outcome: str
    rejected_detail: str
    chosen_sample: int | None
    rejected_sample: int | None
    pairs_version: str = PAIRS_VERSION

    def to_dict(self) -> dict:
        return asdict(self)


def _detail(v: Verdict) -> str:
    if v.parse_error:
        return v.parse_error
    if v.schema_errors:
        return ", ".join(v.schema_errors[:3])
    return ", ".join((v.details.get("argument_problems") or [])[:3])


def _stable(seed: int, *parts: str) -> str:
    return hashlib.sha256("\x1f".join([str(seed), *parts]).encode()).hexdigest()


def pairs_for_record(
    record: TaskRecord, samples: list[str], *, seed: int, max_pairs: int = 2, synthetic: bool = True
) -> list[Pair]:
    """Pairs for one training prompt. Refuses eval-split records and references the verifier rejects."""
    if record.split != "train":
        raise ValueError(f"{record.id}: preference pairs may only be built from the train split")
    verdicts = [verify(record, ModelOutput(s)) for s in samples]

    correct = [(i, s) for i, (s, v) in enumerate(zip(samples, verdicts, strict=True)) if v.correct]
    if correct:
        ci, chosen = min(correct, key=lambda t: _stable(seed, record.id, str(t[0])))
        chosen_source = "policy"
    else:
        if record.reference is None:
            return []
        chosen, ci, chosen_source = reply_text(record.reference), None, "reference"
        if not verify(record, ModelOutput(chosen)).correct:
            raise ValueError(f"{record.id}: reference reply does not pass the verifier")

    # One rejected candidate per category (distinct texts), policy samples first.
    by_cat: dict[str, tuple[int | None, str, str, str, str]] = {}
    for i, (s, v) in enumerate(zip(samples, verdicts, strict=True)):
        cat = CATEGORY.get(v.outcome)
        if cat and cat not in by_cat and s.strip() != chosen.strip():
            by_cat[cat] = (i, s, "policy", v.outcome, _detail(v))
    if synthetic:
        expected_abstain = record.expected.kind == "abstain"
        if not expected_abstain and "false_refusal" not in by_cat:
            reason = "no_suitable_tool" if record.task == "tool_use" else "insufficient_evidence"
            fake = reply_text({"type": "abstain", "reason": reason})
            v = verify(record, ModelOutput(fake))
            by_cat["false_refusal"] = (None, fake, "synthetic", v.outcome, "abstained on an answerable prompt")
        if "syntax" not in by_cat:
            fake = chosen + "\nI hope this helps!"
            v = verify(record, ModelOutput(fake))
            by_cat["syntax"] = (None, fake, "synthetic", v.outcome, _detail(v))

    # Policy rejections before synthetic ones; then a stable order.
    ranked = sorted(by_cat.items(), key=lambda kv: (kv[1][2] != "policy", _stable(seed, record.id, kv[0])))
    return [
        Pair(record.id, record.task, chosen, text, chosen_source, src, cat, outcome, detail, ci, ri)
        for cat, (ri, text, src, outcome, detail) in ranked[:max_pairs]
    ]


def select_balanced(pairs: list[Pair], caps: dict[str, int], seed: int) -> tuple[list[Pair], dict]:
    """Keep at most caps[category] pairs per category, preferring policy rejections, in a stable order."""
    keep, counts = [], Counter()
    ordered = sorted(pairs, key=lambda p: (p.rejected_source != "policy", _stable(seed, p.record_id, p.rejected)))
    for p in ordered:
        if counts[p.rejected_category] < caps.get(p.rejected_category, 0):
            keep.append(p)
            counts[p.rejected_category] += 1
    by_source = Counter((p.rejected_category, p.rejected_source) for p in keep)
    summary = {
        "pairs": len(keep),
        "by_category": dict(counts),
        "by_category_and_source": {f"{c}|{s}": n for (c, s), n in sorted(by_source.items())},
        "chosen_from_reference": sum(p.chosen_source == "reference" for p in keep),
    }
    return sorted(keep, key=lambda p: (p.record_id, p.rejected_category)), summary


# ---------------------------------------------------------------- abstention direction balance
#
# Balancing by rejection category is not enough. An abstain reply is nearly one fixed string, so
# if it sits on the chosen side more often than on the rejected side, DPO pools that surplus into
# it. A recipe balanced only by category had 415 abstain-chosen against 323 abstain-rejected
# reading pairs, and false refusals on answerable SQuAD questions rose from 8.0% (SFT) to 46.6%.
# So pairs are also balanced by direction.

# A reply that starts like an abstain object. It also catches cut-off or otherwise broken
# abstentions: DPO still pushes on their shared leading tokens.
_ABSTAIN_START = re.compile(r'\{\s*"type"\s*:\s*"abstain"')


def is_abstain_reply(text: str) -> bool:
    """True if `text` starts like an abstain object, or parses as one with `type` in any position."""
    s = text.strip()
    if _ABSTAIN_START.match(s):
        return True
    parsed = parse_strict(s)
    return parsed.ok and isinstance(parsed.value, dict) and parsed.value.get("type") == "abstain"


def abstain_direction(p: Pair) -> str:
    """'chosen' if the abstain reply is the preferred side, 'rejected' if it is the dispreferred side, else 'none'."""
    if is_abstain_reply(p.chosen):
        return "chosen"
    if is_abstain_reply(p.rejected):
        return "rejected"
    return "none"


def direction_counts(pairs: list[Pair]) -> dict[str, dict[str, int]]:
    out: dict[str, Counter] = {}
    for p in pairs:
        out.setdefault(p.task, Counter())[abstain_direction(p)] += 1
    return {t: dict(c) for t, c in sorted(out.items())}


def balance_abstain_direction(pairs: list[Pair], seed: int) -> tuple[list[Pair], dict]:
    """Per task, keep equally many abstain-chosen and abstain-rejected pairs (downsampling the larger side).

    Syntax pairs whose chosen reply is an abstention are dropped first: they only add votes for the
    abstain string. A task with abstentions on one side only (e.g. maths, which is always answerable)
    keeps none of its abstain pairs, so the abstain string gets no net push in either direction.
    """
    pool = [p for p in pairs if not (p.rejected_category == "syntax" and abstain_direction(p) == "chosen")]
    dropped_syntax = len(pairs) - len(pool)
    keep: list[Pair] = []
    for task in sorted({p.task for p in pool}):
        mine = [p for p in pool if p.task == task]
        sides = {
            d: sorted(
                (p for p in mine if abstain_direction(p) == d),
                key=lambda p: (p.rejected_source != "policy", _stable(seed, p.record_id, p.rejected)),
            )
            for d in ("chosen", "rejected")
        }
        n = min(len(sides["chosen"]), len(sides["rejected"]))
        keep += [p for p in mine if abstain_direction(p) == "none"] + sides["chosen"][:n] + sides["rejected"][:n]
    report = {
        "dropped_syntax_with_abstain_chosen": dropped_syntax,
        "before": direction_counts(pairs),
        "after": direction_counts(keep),
    }
    return sorted(keep, key=lambda p: (p.record_id, p.rejected_category)), report


def assert_direction_balanced(pairs: list[Pair]) -> None:
    """Hard gate before training: per task, abstain-chosen and abstain-rejected counts must be equal."""
    for task, c in direction_counts(pairs).items():
        if c.get("chosen", 0) != c.get("rejected", 0):
            raise ValueError(f"abstain direction imbalanced for {task}: {c}")
