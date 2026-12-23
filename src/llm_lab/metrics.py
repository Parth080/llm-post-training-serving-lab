"""Aggregate per-example verdicts into slice metrics (version `metrics/1`).

Every rate keeps its denominator. Malformed, truncated and skipped outputs stay in
every denominator they belong to; they are never filtered out.

Slices: one per source (e.g. `bfcl-live_multiple`, `squad2-dev`), one per task family
(`tool_use`, `math`, `grounded_qa`, `regression`) and `all`.

Definitions:
- parse_ok_rate, schema_ok_rate, pass_rate: fraction of items with that stage passed
  (pass = semantically correct, including a correct abstention).
- tool_call_accuracy: pass rate over items whose expected reply is a tool call.
- abstention (over items where abstaining is a possible reply, i.e. grounded_qa and tool_use):
  unanswerable_recall = correct abstentions / items that should be abstained on
  false_refusal_rate  = abstentions on items that should be answered / such items
  abstention_precision = correct abstentions / all abstentions
  abstention_f1 = harmonic mean of precision and recall
- squad_f1_answerable: mean token F1 over answerable grounded_qa items (0 when not an answer).
- ECE: not computed. There is no comparable confidence score yet, so it is reported as
  unavailable with that reason rather than estimated.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

METRICS_VERSION = "metrics/1"


def _rate(num: int, den: int) -> dict[str, Any]:
    return {"value": round(num / den, 4) if den else None, "num": num, "den": den}


def _f1(precision: float | None, recall: float | None) -> float | None:
    """Harmonic mean; 0.0 when either side is 0, None when either is undefined (empty denominator)."""
    if precision and recall:
        return round(2 * precision * recall / (precision + recall), 4)
    return 0.0 if precision is not None and recall is not None else None


def slice_metrics(rows: list[dict]) -> dict[str, Any]:
    """Metrics for one slice. `rows` are evaluation rows as produced by `evaluate.run_eval`."""
    n = len(rows)
    out: dict[str, Any] = {
        "n": n,
        "parse_ok_rate": _rate(sum(r["parse_ok"] for r in rows), n),
        "schema_ok_rate": _rate(sum(r["schema_ok"] for r in rows), n),
        "pass_rate": _rate(sum(r["correct"] for r in rows), n),
        "truncated": sum(bool(r.get("truncated")) for r in rows),
        "skipped": sum(r["outcome"] == "skipped" for r in rows),
        "outcomes": dict(Counter(r["outcome"] for r in rows).most_common()),
    }
    tool = [r for r in rows if r["expected_kind"] == "tool_call"]
    if tool:
        out["tool_call_accuracy"] = _rate(sum(r["correct"] for r in tool), len(tool))
    abst_scope = [r for r in rows if r["task"] in ("grounded_qa", "tool_use")]
    if abst_scope:
        should = [r for r in abst_scope if r["expected_kind"] == "abstain"]
        shouldnt = [r for r in abst_scope if r["expected_kind"] != "abstain"]
        abstained = [r for r in abst_scope if r.get("kind") == "abstain" and r["schema_ok"]]
        tp = sum(r["outcome"] == "correct_abstention" for r in should)
        recall = _rate(tp, len(should))
        precision = _rate(tp, len(abstained))
        out["abstention"] = {
            "unanswerable_recall": recall,
            "false_refusal_rate": _rate(sum(r["outcome"] == "false_refusal" for r in shouldnt), len(shouldnt)),
            "abstention_precision": precision,
            "abstention_f1": _f1(precision["value"], recall["value"]),
        }
    answerable_qa = [r for r in rows if r["task"] == "grounded_qa" and r["expected_kind"] == "answer"]
    if answerable_qa:
        f1s = [r.get("f1") or 0.0 for r in answerable_qa]
        out["squad_f1_answerable"] = round(sum(f1s) / len(f1s), 4)
    out["ece"] = {"value": None, "status": "unavailable", "reason": "no comparable confidence score"}
    return out


def aggregate(rows: list[dict]) -> dict[str, Any]:
    """Metrics for every slice (per source, per task, and `all`), keyed by slice name."""
    by: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by[f"source:{r['source']}"].append(r)
        by[f"task:{r['task']}"].append(r)
        by["all"].append(r)
    return {"metrics_version": METRICS_VERSION, "slices": {k: slice_metrics(v) for k, v in sorted(by.items())}}


def flat_rows(agg: dict[str, Any]) -> list[dict[str, Any]]:
    """One CSV row per (slice, metric) with value, numerator and denominator."""
    out = []
    for name, m in agg["slices"].items():
        for key in ("parse_ok_rate", "schema_ok_rate", "pass_rate", "tool_call_accuracy"):
            if key in m:
                out.append({"slice": name, "metric": key, **m[key]})
        for key, v in (m.get("abstention") or {}).items():
            if isinstance(v, dict):
                out.append({"slice": name, "metric": key, **v})
            else:
                out.append({"slice": name, "metric": key, "value": v, "num": None, "den": None})
        if "squad_f1_answerable" in m:
            out.append(
                {
                    "slice": name,
                    "metric": "squad_f1_answerable",
                    "value": m["squad_f1_answerable"],
                    "num": None,
                    "den": None,
                }
            )
    return out
