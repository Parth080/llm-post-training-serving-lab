"""Freeze the evaluation set and the few-shot examples.

    uv run python scripts/make_eval_subset.py

Writes data/manifests/<data_version>/<eval version>.json with the evaluation ids and
the few-shot ids per task. Evaluation loads these ids; it never re-samples.
"""

from __future__ import annotations

import hashlib
import json
import tomllib
from collections import Counter
from pathlib import Path

from llm_lab.data.splits import source_key
from llm_lab.evaluate import select_few_shot
from llm_lab.records import read_records

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    cfg = tomllib.loads((ROOT / "configs" / "eval.toml").read_text())
    rec_dir = ROOT / "artifacts" / "data" / cfg["data_version"] / "records"
    seed = cfg["seed"]

    pool = list(read_records(rec_dir / "test.jsonl")) + list(read_records(rec_dir / "regression.jsonl"))
    buckets: dict[str, list] = {}
    for r in pool:
        key = source_key(r)
        if key == "squad2-dev":
            key += "-answerable" if r.answerable else "-unanswerable"
        buckets.setdefault(key, []).append(r)
    ids = []
    for key, items in sorted(buckets.items()):
        items.sort(key=lambda r: hashlib.sha256(f"{seed}:{r.id}".encode()).hexdigest())
        ids += [r.id for r in items[: cfg["subset"].get(key, len(items))]]

    train = list(read_records(rec_dir / "train.jsonl"))
    shots = select_few_shot(train, cfg["few_shot"], seed)
    out = {
        "version": cfg["version"],
        "data_version": cfg["data_version"],
        "config": cfg,
        "counts": dict(sorted(Counter(i.split("/")[0] for i in ids).items())),
        "total": len(ids),
        "few_shot": {task: [r.id for r in rs] for task, rs in shots.items()},
        "eval_ids": sorted(ids),
    }
    path = ROOT / "data" / "manifests" / cfg["data_version"] / f"{cfg['version']}.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("version", "total", "counts", "few_shot")}, indent=2))


if __name__ == "__main__":
    main()
