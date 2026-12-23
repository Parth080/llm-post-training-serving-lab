"""Build task records, split manifests and the leakage report from pinned public datasets.

    uv run python scripts/prepare_data.py [--config FILE] [--cache-dir DIR] [--skip-source xlam]

    uv run python scripts/prepare_data.py                     # everything (xLAM needs accepted terms on HF)
    uv run python scripts/prepare_data.py --skip-source xlam  # without xLAM, recorded as skipped

Every source is pinned to a revision and its raw row count is checked (configs/data.toml), so the
outputs are bit-identical on every machine; summary.json records the digests to compare against.
Only xLAM can be skipped: it is a gated dataset (accept its terms on Hugging Face and log in), while
every other source is either an evaluation set or a training pool the configs cannot do without. A
build without xLAM differs from data-v1 and is only useful for looking around.

Outputs (both gitignored, rebuilt by this script):
    artifacts/data/<version>/records/<split>.jsonl  full records
    data/manifests/<version>/<split>.jsonl          id, source, group, digest per item
    data/manifests/<version>/summary.json           config, sources, counts, leak report, file digests
    data/manifests/<version>/contamination_dropped.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import tomllib
from pathlib import Path

import pyarrow.parquet as pq

from llm_lab.data import convert, splits
from llm_lab.data.sources import BFCL_IRRELEVANCE, BFCL_WITH_ANSWERS, SOURCE_BY_KEY, SOURCES, fetch
from llm_lab.data.text import short_hash
from llm_lab.records import TaskRecord

ROOT = Path(__file__).resolve().parents[1]


SKIPPABLE_SOURCES = ("xlam",)  # see the module docstring
READ_CHUNK_BYTES = 1 << 20


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(READ_CHUNK_BYTES), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json(record: TaskRecord) -> str:
    return json.dumps(record.model_dump(mode="json"), ensure_ascii=False, sort_keys=True)


def load_rows(path: Path) -> list[dict]:
    """Rows of a parquet, JSON-array or JSON-lines source file."""
    if path.suffix == ".parquet":
        return pq.read_table(path).to_pylist()
    text = path.read_text(encoding="utf-8")
    return (
        json.loads(text) if text.lstrip().startswith("[") else [json.loads(x) for x in text.splitlines() if x.strip()]
    )


def cap(records: list[TaskRecord], n: int, seed: int) -> list[TaskRecord]:
    """A deterministic hash-ordered sample of `n` records (the same on every machine)."""
    return sorted(records, key=lambda r: short_hash(str(seed), r.id))[:n]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "configs" / "data.toml"), help="data config (version, caps, seed)")
    ap.add_argument("--cache-dir", default=str(ROOT / "artifacts" / "hf-cache"), help="download cache for sources")
    ap.add_argument(
        "--skip-source",
        action="append",
        default=[],
        choices=SKIPPABLE_SOURCES,
        help="leave out a gated source (recorded in summary.json); repeatable",
    )
    args = ap.parse_args()
    cfg = tomllib.loads(Path(args.config).read_text())
    seed, version = cfg["seed"], cfg["version"]
    t0 = time.time()

    raw: dict[str, list[dict]] = {}
    files: dict[str, dict] = {}
    for src in SOURCES:
        base_key = src.key.removesuffix("-answers")
        if src.key in args.skip_source or base_key in args.skip_source:
            continue
        path = fetch(src, args.cache_dir)
        raw[src.key] = load_rows(path)
        files[src.key] = {
            "repo_id": src.repo_id,
            "revision": src.revision,
            "path": src.path,
            "license": src.license,
            "role": src.role,
            "sha256": sha256_file(path),
            "rows": len(raw[src.key]),
        }
        expected = cfg["expected_raw_counts"].get(src.key)
        if expected is not None and expected != len(raw[src.key]):
            print(f"ERROR {src.key}: {len(raw[src.key])} rows, expected {expected}", file=sys.stderr)
            return 1

    stats: dict[str, dict] = {}
    records: list[TaskRecord] = []

    def add(key: str, result: tuple[list[TaskRecord], convert.ConvertStats]) -> list[TaskRecord]:
        recs, st = result
        stats[key] = st.to_dict()
        records.extend(recs)
        return recs

    add("gsm8k-train", convert.gsm8k(raw["gsm8k-train"], SOURCE_BY_KEY["gsm8k-train"]))
    add("gsm8k-test", convert.gsm8k(raw["gsm8k-test"], SOURCE_BY_KEY["gsm8k-test"]))

    squad_train, st = convert.squad_v2(raw["squad2-train"], SOURCE_BY_KEY["squad2-train"])
    answerable = cap([r for r in squad_train if r.answerable], cfg["caps"]["squad2-train-answerable"], seed)
    unanswerable = cap([r for r in squad_train if not r.answerable], cfg["caps"]["squad2-train-unanswerable"], seed)
    stats["squad2-train"] = {
        **st.to_dict(),
        "after_caps": {"answerable": len(answerable), "unanswerable": len(unanswerable)},
    }
    records.extend(answerable + unanswerable)
    add("squad2-dev", convert.squad_v2(raw["squad2-dev"], SOURCE_BY_KEY["squad2-dev"]))

    add("mmlu-test", convert.mmlu_regression(raw["mmlu-test"], SOURCE_BY_KEY["mmlu-test"], cfg["mmlu_per_subject"]))

    for c in BFCL_WITH_ANSWERS + BFCL_IRRELEVANCE:
        key = f"bfcl-{c}"
        answers = raw[f"{key}-answers"] if c in BFCL_WITH_ANSWERS else None
        add(key, convert.bfcl(raw[key], answers, SOURCE_BY_KEY[key], c))

    if "xlam" in raw:
        xl, st = convert.xlam(raw["xlam"], SOURCE_BY_KEY["xlam"])
        xl = cap(xl, cfg["caps"]["xlam"], seed)
        stats["xlam"] = {**st.to_dict(), "after_caps": len(xl)}
        records.extend(xl)
        irr, st = convert.xlam_irrelevance(xl, SOURCE_BY_KEY["xlam"], cfg["caps"]["xlam-irrelevance"], seed)
        stats["xlam-irrelevance"] = st.to_dict()
        records.extend(irr)
    else:
        stats["xlam"] = {"status": "skipped", "reason": "--skip-source"}

    records = splits.assign_splits(records, seed=seed, validation_fraction=cfg["validation_fraction"])
    splits.check_integrity(records)
    records, leaks = splits.remove_contamination(records, ngram_n=cfg["ngram_n"])
    splits.check_integrity(records)

    rec_dir = ROOT / "artifacts" / "data" / version / "records"
    man_dir = ROOT / "data" / "manifests" / version
    rec_dir.mkdir(parents=True, exist_ok=True)
    man_dir.mkdir(parents=True, exist_ok=True)
    digests: dict[str, dict] = {}
    for split in ("train", "validation", "test", "regression"):
        part = sorted((r for r in records if r.split == split), key=lambda r: r.id)
        rec_path, man_path = rec_dir / f"{split}.jsonl", man_dir / f"{split}.jsonl"
        with open(rec_path, "w", encoding="utf-8") as rf, open(man_path, "w", encoding="utf-8") as mf:
            for r in part:
                line = canonical_json(r)
                rf.write(line + "\n")
                mf.write(
                    json.dumps(
                        {
                            "id": r.id,
                            "source": splits.source_key(r),
                            "group_id": r.group_id,
                            "digest": hashlib.sha256(line.encode()).hexdigest()[:16],
                        }
                    )
                    + "\n"
                )
        digests[split] = {
            "items": len(part),
            "manifest_sha256": sha256_file(man_path),
            "records_sha256": sha256_file(rec_path),
        }
    with open(man_dir / "contamination_dropped.jsonl", "w", encoding="utf-8") as f:
        for rid, reason in sorted(leaks.dropped.items()):
            f.write(json.dumps({"id": rid, "reason": reason}) + "\n")

    summary = {
        "version": version,
        "config": cfg,
        "skipped_sources": args.skip_source,
        "source_files": files,
        "conversion": stats,
        "counts": splits.summarize(records),
        "contamination": leaks.to_dict(),
        "outputs": digests,
        "seconds": round(time.time() - t0, 1),
    }
    (man_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "counts": summary["counts"]["by_split"],
                "contamination": summary["contamination"],
                "seconds": summary["seconds"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
