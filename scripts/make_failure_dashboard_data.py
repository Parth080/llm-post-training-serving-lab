"""Build the data files behind the base-model failure dashboard.

    uv run python scripts/make_failure_dashboard_data.py RUN_DIR_ZERO RUN_DIR_FEW OUT_DIR

Reads per-example predictions of an evaluation run (zero- and few-shot) and the data-v1
test/regression records, and writes two JSON files ({rows, meta}):
  outcomes.json  - exact outcome counts for every evaluated item, by mode, task and source
  examples.json  - up to N failing examples per (mode, source, outcome): prompt, expected,
                   raw model output and the verifier's reason (texts trimmed for size)
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_lab.records import read_records  # noqa: E402

PER_GROUP = 10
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


def expected_text(r) -> str:
    e = r.expected
    if e.kind == "abstain":
        return f'abstain ("{e.reason}")'
    if e.kind == "answer":
        return " | ".join(str(v) for v in e.values[:4])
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
    zero_dir, few_dir, out = (Path(a) for a in sys.argv[1:4])
    out.mkdir(parents=True, exist_ok=True)
    rec_dir = ROOT / "artifacts" / "data" / "data-v1" / "records"
    records = {r.id: r for split in ("test", "regression") for r in read_records(rec_dir / f"{split}.jsonl")}

    counts: Counter = Counter()
    groups: dict[tuple, list] = defaultdict(list)
    run_ids = {}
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
                    "question": trim(user, 900),
                    "tools": ", ".join(t.get("function", t)["name"] for t in r.tools[:8]),
                    "expected": trim(expected_text(r), 400),
                    "output": trim(p.get("output"), 900),
                    "reason": trim(reason, 200),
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
