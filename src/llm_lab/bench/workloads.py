"""Seeded request manifests for the serving benchmark (version `bench-workloads/1`).

Every engine gets the same manifest: the same requests, models, order, arrival times and token
budgets. Manifests hold ids and settings only; prompt text comes from the verified records.

Workloads:
- quality: a stratified subset of eval-core-v1, sent once per model (base and every adapter),
  to check that served outputs score like the offline evaluation.
- shared_prefix: SQuAD v2 questions grouped by passage. All questions about one passage go to the
  same adapter, back to back, so an engine can reuse the passage's KV cache (prefix caching is
  per adapter, because LoRA changes the keys and values).
- json_paired: unique prompts, each sent unconstrained and constrained to the contract schema.
- burst: open-loop arrivals in bursts of mixed prompt lengths.

Ordering uses seeded SHA-256 keys rather than `random`, so a manifest depends only on the
records, the arguments and the seed. `manifest_digest` fingerprints a manifest so runs can
show they used the same one.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import asdict, dataclass

from llm_lab.records import TaskRecord

WORKLOADS_VERSION = "bench-workloads/1"


@dataclass(frozen=True)
class Request:
    """One benchmark request. Holds ids only; the prompt is rendered from the record at send time."""

    request_id: str
    workload: str
    item_id: str
    model: str  # "base" or an adapter key
    constrained: bool = False
    arrival_s: float | None = None  # open-loop arrival offset; None for closed-loop workloads
    group: str | None = None  # shared prefix group (passage)
    first_in_group: bool | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def _order(seed: int, key: str) -> str:
    """Seeded sort key: a stable pseudo-random order that does not depend on input order."""
    return hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()


def _require_adapters(adapters: list[str]) -> None:
    if not adapters:
        raise ValueError("at least one adapter is needed to assign requests to models")


def bucket(r: TaskRecord) -> str:
    """Stratum for the quality subset: the source, with SQuAD split by answerability."""
    src = r.id.split("/")[0]
    if src == "squad2-dev":
        return f"{src}-{'answerable' if r.answerable else 'unanswerable'}"
    return src


def quality_items(records: list[TaskRecord], per_bucket: int, seed: int) -> list[str]:
    """Up to `per_bucket` record ids per bucket, chosen in seeded order and returned sorted."""
    by: dict[str, list[TaskRecord]] = defaultdict(list)
    for r in records:
        by[bucket(r)].append(r)
    ids = []
    for _, rs in sorted(by.items()):
        rs.sort(key=lambda r: _order(seed, r.id))
        ids += [r.id for r in rs[:per_bucket]]
    return sorted(ids)


def quality(records: list[TaskRecord], models: list[str], per_bucket: int, seed: int) -> list[Request]:
    """The same quality subset sent once to each model."""
    ids = quality_items(records, per_bucket, seed)
    return [Request(f"quality/{m}/{i}", "quality", i, m) for m in models for i in ids]


def passage_of(r: TaskRecord) -> str:
    """The context part of a SQuAD prompt (everything before the question)."""
    return r.messages[-1].content.split("\n\nQuestion:")[0]


def shared_prefix(
    records: list[TaskRecord], adapters: list[str], min_questions: int, max_groups: int | None, seed: int
) -> list[Request]:
    """SQuAD dev passages with at least `min_questions` questions; each passage's questions go to one adapter."""
    _require_adapters(adapters)
    groups: dict[str, list[TaskRecord]] = defaultdict(list)
    for r in records:
        if r.id.startswith("squad2-dev/"):
            groups[passage_of(r)].append(r)
    keep = [g for g in groups.values() if len(g) >= min_questions]
    keep.sort(key=lambda g: _order(seed, min(r.id for r in g)))
    if max_groups:
        keep = keep[:max_groups]
    out = []
    for gi, g in enumerate(keep):
        model = adapters[gi % len(adapters)]
        gid = f"p{gi:03d}"
        for qi, r in enumerate(sorted(g, key=lambda r: _order(seed, r.id))):
            out.append(
                Request(f"shared_prefix/{gid}/{r.id}", "shared_prefix", r.id, model, group=gid, first_in_group=qi == 0)
            )
    return out


def json_paired(records: list[TaskRecord], adapters: list[str], n: int, seed: int, exclude: set[str]) -> list[Request]:
    """`n` records not in `exclude`, each sent once unconstrained and once constrained to the contract schema."""
    _require_adapters(adapters)
    pool = sorted((r for r in records if r.id not in exclude), key=lambda r: _order(seed, "json:" + r.id))[:n]
    out = []
    for k, r in enumerate(pool):
        model = adapters[k % len(adapters)]
        for constrained in (False, True):
            tag = "constrained" if constrained else "free"
            out.append(Request(f"json_paired/{tag}/{r.id}", "json_paired", r.id, model, constrained=constrained))
    return out


def burst(
    records: list[TaskRecord],
    adapters: list[str],
    bursts: int,
    per_burst: int,
    gap_s: float,
    seed: int,
    exclude: set[str],
    length_of: dict[str, int],
) -> list[Request]:
    """`bursts` waves of `per_burst` requests, `gap_s` apart. Each wave mixes short, medium and long prompts.

    Eligible records (not excluded, with a known prompt length) are split by prompt length into
    thirds. Requests cycle short, medium, long; each third is walked in seeded order and wraps
    around (reusing items) only if it runs out. Raises ValueError unless `per_burst` is a
    positive multiple of 3 and every third has at least one record.
    """
    if bursts < 1 or per_burst < 1 or per_burst % 3:
        # Item k of every third is taken on the k-th short/medium/long cycle. That bookkeeping
        # only lines up across bursts when each burst holds whole cycles; otherwise items repeat
        # or get skipped.
        raise ValueError(
            "burst needs bursts >= 1 and per_burst a positive multiple of 3, "
            f"got bursts={bursts}, per_burst={per_burst}"
        )
    _require_adapters(adapters)
    pool = sorted((r for r in records if r.id not in exclude and r.id in length_of), key=lambda r: length_of[r.id])
    if len(pool) < 3:
        raise ValueError(f"burst needs at least 3 eligible records (one per length third), got {len(pool)}")
    thirds = [pool[: len(pool) // 3], pool[len(pool) // 3 : 2 * len(pool) // 3], pool[2 * len(pool) // 3 :]]
    for t in thirds:
        t.sort(key=lambda r: _order(seed, "burst:" + r.id))
    out, used = [], 0
    for b in range(bursts):
        for k in range(per_burst):
            third = thirds[k % 3]
            r = third[(used // 3) % len(third)]
            used += 1
            model = adapters[(b * per_burst + k) % len(adapters)]
            out.append(Request(f"burst/{b:02d}/{k:03d}/{r.id}", "burst", r.id, model, arrival_s=round(b * gap_s, 3)))
    return out


def manifest_digest(requests: list[Request]) -> str:
    """SHA-256 over every request's fields, in order. Equal digests mean identical manifests."""
    h = hashlib.sha256()
    for q in requests:
        h.update(repr(sorted(q.to_dict().items())).encode())
    return h.hexdigest()
