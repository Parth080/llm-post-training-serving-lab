"""Re-score saved predictions with the current verifier, without a GPU.

    uv run python scripts/rescore_predictions.py RUN_DIR [RUN_DIR ...] [--check] [--strict-abstention-reason]

RUN_DIR is an evaluation output folder holding `predictions.jsonl` (and usually `metrics.json`),
as written by scripts/evaluate.py. Records come from `--records-dir`, which
scripts/prepare_data.py builds.

--check
    Recompute every verdict and the full metrics, and exit 1 unless both match what is stored.
    Use it after changing the verifier or the metrics code: published numbers must not move.
--strict-abstention-reason
    Also report pass rates when an abstention only counts if its reason matches the expected one
    (`insufficient_evidence` for unanswerable passages, `no_suitable_tool` when no tool fits).
    The main metric gives credit for any abstention on an item that should be abstained on.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from llm_lab import metrics
from llm_lab.records import TaskRecord, read_records
from llm_lab.verify import ModelOutput, verify

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RECORDS = ROOT / "artifacts" / "data" / "data-v1" / "records"
EVAL_SPLITS = ("test", "regression")
# Row fields a re-run of the verifier must reproduce exactly.
VERDICT_FIELDS = ("outcome", "correct", "parse_ok", "schema_ok", "kind", "truncated", "f1")
SLICES = ("all", "task:tool_use", "task:math", "task:grounded_qa", "task:regression")


def load_records(records_dir: Path) -> dict[str, TaskRecord]:
    missing = [s for s in EVAL_SPLITS if not (records_dir / f"{s}.jsonl").exists()]
    if missing:
        raise SystemExit(f"records missing in {records_dir} ({', '.join(missing)}): run scripts/prepare_data.py first")
    return {r.id: r for s in EVAL_SPLITS for r in read_records(records_dir / f"{s}.jsonl")}


def rescore(rows: list[dict], records: dict[str, TaskRecord]) -> tuple[list[dict], int]:
    """Re-verified copies of `rows`, and how many correct abstentions gave the wrong reason."""
    out, wrong_reason = [], 0
    for row in rows:
        if row["outcome"] == "skipped":  # prompt too long: never generated, stays in the denominator
            out.append(row)
            continue
        record = records.get(row["id"])
        if record is None:
            raise SystemExit(f"{row['id']} is not in the records: wrong --records-dir or data version?")
        v = verify(record, ModelOutput(row["output"], finish_reason=row["finish_reason"]))
        wrong_reason += v.outcome == "correct_abstention" and not v.details.get("reason_matches", True)
        out.append(
            {
                **row,
                "outcome": v.outcome,
                "correct": v.correct,
                "parse_ok": v.parse_ok,
                "schema_ok": v.schema_ok,
                "kind": v.kind,
                "truncated": v.details.get("truncated", False),
                "f1": v.details.get("f1"),
                "reason_matches": v.details.get("reason_matches"),
            }
        )
    return out, wrong_reason


def strict_rows(rows: list[dict]) -> list[dict]:
    """Rows where an abstention with the wrong reason counts as incorrect."""
    return [
        {**r, "correct": False} if r["outcome"] == "correct_abstention" and r.get("reason_matches") is False else r
        for r in rows
    ]


def differences(old: list[dict], new: list[dict], stored_metrics: dict | None) -> list[str]:
    problems = [
        f"{a['id']}: {field} {a.get(field)!r} -> {b.get(field)!r}"
        for a, b in zip(old, new, strict=True)
        for field in VERDICT_FIELDS
        if a.get(field) != b.get(field)
    ]
    if stored_metrics is None:
        problems.append("metrics.json missing, so the metrics cannot be compared")
    elif metrics.aggregate(new) != stored_metrics:
        problems.append("recomputed metrics differ from metrics.json")
    return problems


def pass_rates(rows: list[dict]) -> dict[str, float]:
    sliced = metrics.aggregate(rows)["slices"]
    return {name: sliced[name]["pass_rate"]["value"] for name in SLICES if name in sliced}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dirs", nargs="+", type=Path, help="evaluation folders containing predictions.jsonl")
    ap.add_argument("--records-dir", type=Path, default=DEFAULT_RECORDS, help="folder with test/regression records")
    ap.add_argument("--check", action="store_true", help="exit 1 unless verdicts and metrics match what is stored")
    ap.add_argument(
        "--strict-abstention-reason", action="store_true", help="also report pass rates that require the right reason"
    )
    args = ap.parse_args()

    records = load_records(args.records_dir)
    failed = False
    for run_dir in args.run_dirs:
        pred_path = run_dir / "predictions.jsonl"
        if not pred_path.exists():
            raise SystemExit(f"{pred_path} not found")
        rows = [json.loads(line) for line in pred_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        new_rows, wrong_reason = rescore(rows, records)
        report: dict = {"run": run_dir.name, "items": len(rows), "pass_rate": pass_rates(new_rows)}
        if args.strict_abstention_reason:
            report["abstentions_with_wrong_reason"] = wrong_reason
            report["strict_pass_rate"] = pass_rates(strict_rows(new_rows))
        if args.check:
            metrics_path = run_dir / "metrics.json"
            stored = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else None
            problems = differences(rows, new_rows, stored)
            report["check"] = "ok" if not problems else problems[:20]
            failed |= bool(problems)
        print(json.dumps(report, indent=2))
    if failed:
        print("CHECK FAILED: re-scored results differ from the stored ones", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
