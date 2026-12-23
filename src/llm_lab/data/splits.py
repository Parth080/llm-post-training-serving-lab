"""Split assignment and train/test separation checks.

Guarantees, enforced here and covered by tests:

1. eval_only sources (benchmarks, official test splits, the regression set) are only
   ever assigned to "test" or "regression". They can never reach train or validation.
2. train_pool sources are split into train/validation by a seeded hash of group_id,
   so related items (one article, duplicate questions, a query and its variants)
   always share a split.
3. A train or validation item is dropped if its prompt is a normalised exact
   duplicate of an eval prompt, or shares any word n-gram (default 13) with one.
   Every drop is recorded with its reason.
4. No id is repeated, and no group spans more than one split. Either violation
   raises an error, because it means the pipeline itself is broken.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field

from llm_lab.data.sources import SOURCE_BY_KEY
from llm_lab.data.text import fingerprint, ngram_hashes, short_hash
from llm_lab.records import TaskRecord

TRAIN_SIDE = ("train", "validation")
EVAL_SIDE = ("test", "regression")


class SplitIntegrityError(RuntimeError):
    """The split pipeline broke one of the guarantees above."""


def source_key(record: TaskRecord) -> str:
    """The source key that prefixes every record id, e.g. "gsm8k-train"."""
    return record.id.split("/", 1)[0]


def prompt_text(record: TaskRecord) -> str:
    """The text the model must not have seen during training: the final user turn."""
    return record.messages[-1].content


def assign_split(record: TaskRecord, *, seed: int, validation_fraction: float) -> str:
    """The split for one record: fixed by role for eval_only sources, else a seeded hash of its group."""
    src = SOURCE_BY_KEY[source_key(record)]
    if src.role == "eval_only":
        return "regression" if record.task == "regression" else "test"
    bucket = int(short_hash(str(seed), record.group_id), 16) / 16**12  # 12 hex digits -> uniform in [0, 1)
    return "validation" if bucket < validation_fraction else "train"


def assign_splits(records: list[TaskRecord], *, seed: int, validation_fraction: dict[str, float]) -> list[TaskRecord]:
    """Copies of `records` with `split` set. `validation_fraction` is per source key (default 0)."""
    out = []
    for r in records:
        split = assign_split(r, seed=seed, validation_fraction=validation_fraction.get(source_key(r), 0.0))
        if SOURCE_BY_KEY[source_key(r)].role == "eval_only" and split in TRAIN_SIDE:
            raise SplitIntegrityError(f"eval_only item {r.id} assigned to {split}")  # unreachable by design
        out.append(r.model_copy(update={"split": split}))
    return out


@dataclass
class LeakReport:
    ngram_n: int
    dropped: dict[str, str] = field(default_factory=dict)  # train-side id -> reason
    by_reason_and_source: Counter = field(default_factory=Counter)

    def to_dict(self) -> dict:
        return {
            "ngram_n": self.ngram_n,
            "dropped_total": len(self.dropped),
            "dropped_by_reason_and_source": {f"{k[0]}|{k[1]}": v for k, v in sorted(self.by_reason_and_source.items())},
        }


def check_integrity(records: list[TaskRecord]) -> None:
    """Raise SplitIntegrityError on duplicate ids, unsplit records, split-spanning groups or eval data in training."""
    ids = Counter(r.id for r in records)
    dupes = [i for i, c in ids.items() if c > 1]
    if dupes:
        raise SplitIntegrityError(f"duplicate ids: {dupes[:5]}")
    group_splits: dict[str, set[str]] = defaultdict(set)
    for r in records:
        if r.split is None:
            raise SplitIntegrityError(f"{r.id} has no split")
        group_splits[r.group_id].add(r.split)
    spanning = [g for g, s in group_splits.items() if len(s) > 1]
    if spanning:
        raise SplitIntegrityError(f"groups span splits: {spanning[:5]}")
    for r in records:
        if SOURCE_BY_KEY[source_key(r)].role == "eval_only" and r.split in TRAIN_SIDE:
            raise SplitIntegrityError(f"eval_only item {r.id} is in {r.split}")


def remove_contamination(records: list[TaskRecord], *, ngram_n: int = 13) -> tuple[list[TaskRecord], LeakReport]:
    """Drop train/validation items that duplicate or overlap any test/regression prompt."""
    report = LeakReport(ngram_n=ngram_n)
    eval_prompts = [prompt_text(r) for r in records if r.split in EVAL_SIDE]
    eval_fps = {fingerprint(t) for t in eval_prompts}
    eval_grams: set[bytes] = set()
    for t in eval_prompts:
        eval_grams |= ngram_hashes(t, ngram_n)
    kept = []
    for r in records:
        if r.split in TRAIN_SIDE:
            text = prompt_text(r)
            reason = None
            if fingerprint(text) in eval_fps:
                reason = "exact_duplicate_of_eval_prompt"
            elif not ngram_hashes(text, ngram_n).isdisjoint(eval_grams):
                reason = f"shares_{ngram_n}gram_with_eval_prompt"
            if reason:
                report.dropped[r.id] = reason
                report.by_reason_and_source[(reason, source_key(r))] += 1
                continue
        kept.append(r)
    return kept, report


def summarize(records: list[TaskRecord]) -> dict:
    """Record counts per split, and per (split, source, label)."""
    counts: Counter = Counter()
    for r in records:
        label = r.expected.kind if r.answerable is None else ("answerable" if r.answerable else "unanswerable")
        counts[(r.split, source_key(r), label)] += 1
    by_split = Counter(r.split for r in records)
    return {
        "total": len(records),
        "by_split": dict(sorted(by_split.items())),
        "by_split_source_label": {f"{s}|{k}|{lab}": n for (s, k, lab), n in sorted(counts.items())},
    }
