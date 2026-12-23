"""Build the data files behind the base-model failure dashboard (CPU only).

    uv run python scripts/make_failure_dashboard_data.py RUN_DIR_ZERO RUN_DIR_FEW OUT_DIR [--records-dir DIR]

Reads the per-example predictions of a zero-shot and a few-shot evaluate.py run and the data-v1
test/regression records, and writes two JSON files ({rows, meta}) to OUT_DIR:
  outcomes.json  - exact outcome counts for every evaluated item, by mode, task and source
  examples.json  - up to 10 failing examples per (mode, source, outcome), picked by id hash: prompt,
                   expected reply, raw model output and the verifier's reason (texts trimmed for size)
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

# _common (in this folder) also puts src/ on sys.path for the llm_lab imports.
from _common import DEFAULT_RECORDS_DIR, records_file, require_file
from llm_lab.records import TaskRecord, read_records

PER_GROUP = 10  # failing examples kept per (mode, source, outcome)
# Character limits for the dashboard's text cells.
QUESTION_CHARS, OUTPUT_CHARS, EXPECTED_CHARS, REASON_CHARS = 900, 900, 400, 200
MAX_TOOLS_LISTED = 8
MAX_EXPECTED_VALUES = 4
TASK_LABEL = {
    "tool_use": "Tool calls (BFCL)",
    "math": "Math (GSM8K)",
    "grounded_qa": "Reading (SQuAD v2)",
    "regression": "General knowledge (MMLU)",
}
OUTCOME_LABEL = {
    "correct": "Correct",
    "correct_abstention": "Correct refusal",
    "wrong_answer": "Wrong answer",
    "wrong_tool_call": "Wrong tool call",
    "wrong_kind": "Wrong reply type",
    "missed_abstention": "Answered when it should refuse (hallucination)",
    "false_refusal": "Refused when it could answer",
    "parse_error": "Broken JSON",
    "schema_error": "JSON breaks the format rules",
    "skipped": "Skipped (prompt too long)",
}


def trim(text: str | None, n: int) -> str:
    text = text or ""
    return text if len(text) <= n else text[: n - 1] + "…"


def expected_text(r: TaskRecord) -> str:
    """The reference reply in one line: accepted answers, the abstain reason, or the expected calls."""
    e = r.expected
    if e.kind == "abstain":
        return f'abstain ("{e.reason}")'
    if e.kind == "answer":
        return " | ".join(str(v) for v in e.values[:MAX_EXPECTED_VALUES])
    parts = []
    for c in e.calls:
        args = ", ".join(
            f"{k}={json.dumps(a.values[0], ensure_ascii=False) if a.values else '(omit)'}"
            + (" (optional)" if a.may_omit else "")
            for k, a in c.arguments.items()
        )
        parts.append(f"{c.name}({args})")
    return "; ".join(parts)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("zero_dir", type=Path, help="zero-shot evaluate.py run folder")
    ap.add_argument("few_dir", type=Path, help="few-shot evaluate.py run folder")
    ap.add_argument("out", type=Path, help="output folder for outcomes.json and examples.json")
    ap.add_argument("--records-dir", default=str(DEFAULT_RECORDS_DIR), help="records from scripts/prepare_data.py")
    args = ap.parse_args()
    zero_dir, few_dir, out = args.zero_dir, args.few_dir, args.out
    for d in (zero_dir, few_dir):
        for name in ("run.json", "predictions.jsonl"):
            require_file(d / name, "pass evaluation run folders written by scripts/evaluate.py")
    records = {r.id: r for split in ("test", "regression") for r in read_records(records_file(args.records_dir, split))}
    out.mkdir(parents=True, exist_ok=True)

    counts: Counter[tuple[str, str, str, str]] = Counter()
    groups: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    run_ids: dict[str, str] = {}
    for mode, d in (("zero-shot", zero_dir), ("few-shot", few_dir)):
        run_ids[mode] = json.loads((d / "run.json").read_text())["run_id"]
        for line in (d / "predictions.jsonl").open(encoding="utf-8"):
            p = json.loads(line)
            counts[(mode, p["task"], p["source"], p["outcome"])] += 1
            if p["outcome"] not in ("correct", "correct_abstention"):
                groups[(mode, p["source"], p["outcome"])].append(p)

    outcome_rows = [
        {
            "mode": m,
            "task": TASK_LABEL[t],
            "source": s,
            "outcome": OUTCOME_LABEL.get(o, o),
            "outcome_code": o,
            "correct": o in ("correct", "correct_abstention"),
            "count": n,
        }
        for (m, t, s, o), n in sorted(counts.items())
    ]

    example_rows = []
    for (mode, source, outcome), preds in sorted(groups.items()):
        preds.sort(key=lambda p: hashlib.sha256(p["id"].encode()).hexdigest())
        for p in preds[:PER_GROUP]:
            r = records[p["id"]]
            user = [m.content for m in r.messages if m.role == "user"][-1]
            reason = (
                p.get("parse_error")
                or ", ".join(p.get("schema_errors") or [])
                or ", ".join(p.get("argument_problems") or [])
                or ""
            )
            example_rows.append(
                {
                    "key": f"{mode}|{p['id']}",
                    "id": p["id"],
                    "mode": mode,
                    "task": TASK_LABEL[r.task],
                    "source": source,
                    "outcome": OUTCOME_LABEL.get(outcome, outcome),
                    "outcome_code": outcome,
                    "question": trim(user, QUESTION_CHARS),
                    "tools": ", ".join(t.get("function", t)["name"] for t in r.tools[:MAX_TOOLS_LISTED]),
                    "expected": trim(expected_text(r), EXPECTED_CHARS),
                    "output": trim(p.get("output"), OUTPUT_CHARS),
                    "reason": trim(reason, REASON_CHARS),
                    "truncated": bool(p.get("truncated")),
                }
            )

    code = Path(__file__).read_text()
    meta = [
        {"label": Path(__file__).name, "value": code, "type": "code", "lang": "python"},
        {"label": "Input runs", "value": f"{run_ids['zero-shot']}, {run_ids['few-shot']}"},
    ]
    (out / "outcomes.json").write_text(json.dumps({"rows": outcome_rows, "meta": meta}, ensure_ascii=False))
    (out / "examples.json").write_text(json.dumps({"rows": example_rows, "meta": meta}, ensure_ascii=False))
    print(f"outcomes rows {len(outcome_rows)} (items {sum(counts.values())}), examples {len(example_rows)}")


if __name__ == "__main__":
    main()
