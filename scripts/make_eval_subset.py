"""Freeze the evaluation set and the few-shot examples (CPU only; run after scripts/prepare_data.py).

    uv run python scripts/make_eval_subset.py

Reads configs/eval.toml and the records under artifacts/data/<data_version>/records/, and writes
data/manifests/<data_version>/<eval version>.json (eval-core-v1.json) with the evaluation ids and the
few-shot ids per task. Hash-ordered sampling makes the file identical on every machine. Evaluation
loads these ids; it never re-samples.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tomllib
from collections import Counter

# _common (in this folder) also puts src/ on sys.path for the llm_lab imports.
from _common import ROOT, records_file
from llm_lab.data.splits import source_key
from llm_lab.evaluate import select_few_shot
from llm_lab.records import TaskRecord, read_records


def main() -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    cfg = tomllib.loads((ROOT / "configs" / "eval.toml").read_text())
    rec_dir = ROOT / "artifacts" / "data" / cfg["data_version"] / "records"
    seed = cfg["seed"]

    pool = list(read_records(records_file(rec_dir, "test"))) + list(read_records(records_file(rec_dir, "regression")))
    buckets: dict[str, list[TaskRecord]] = {}
    for r in pool:
        key = source_key(r)
        if key == "squad2-dev":
            key += "-answerable" if r.answerable else "-unanswerable"
        buckets.setdefault(key, []).append(r)
    ids: list[str] = []
    for key, items in sorted(buckets.items()):
        items.sort(key=lambda r: hashlib.sha256(f"{seed}:{r.id}".encode()).hexdigest())
        ids += [r.id for r in items[: cfg["subset"].get(key, len(items))]]

    train = list(read_records(records_file(rec_dir, "train")))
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
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("version", "total", "counts", "few_shot")}, indent=2))


if __name__ == "__main__":
    main()
