"""Latency statistics for the serving benchmark.

Percentiles use the nearest-rank method: the reported value is always an observed
latency, never an interpolation between two requests.
"""

from __future__ import annotations

import math
from collections.abc import Iterable


def percentile(values: Iterable[float | None], p: float) -> float | None:
    """Nearest-rank `p`-th percentile (0 < p <= 100), ignoring None; None if no values."""
    xs = sorted(v for v in values if v is not None)
    if not xs:
        return None
    k = max(1, math.ceil(p / 100 * len(xs)))
    return xs[k - 1]


def dist(values: Iterable[float | None]) -> dict:
    """Count, mean and p50/p95/p99 of the non-None values, rounded to 4 decimals."""
    xs = [v for v in values if v is not None]
    if not xs:
        return {"n": 0, "mean": None, "p50": None, "p95": None, "p99": None}
    return {
        "n": len(xs),
        "mean": round(sum(xs) / len(xs), 4),
        "p50": round(percentile(xs, 50), 4),
        "p95": round(percentile(xs, 95), 4),
        "p99": round(percentile(xs, 99), 4),
    }


def tpot(e2e_s: float | None, ttft_s: float | None, output_tokens: int | None) -> float | None:
    """Time per output token after the first, from client timestamps and a shared token count."""
    if e2e_s is None or ttft_s is None or not output_tokens or output_tokens < 2:
        return None
    return (e2e_s - ttft_s) / (output_tokens - 1)


def summarize(rows: list[dict], window_s: float | None = None) -> dict:
    """Summary of one (engine, workload, setting) cell. Every request counts: errors and timeouts are reported."""
    ok = [r for r in rows if r.get("status") == "ok"]
    out_tokens = sum(r.get("output_tokens") or 0 for r in ok)
    if window_s is None and rows:
        starts = [r["t_send"] for r in rows if r.get("t_send") is not None]
        ends = [r["t_done"] for r in rows if r.get("t_done") is not None]
        window_s = (max(ends) - min(starts)) if starts and ends else None
    return {
        "requests": len(rows),
        "ok": len(ok),
        "errors": sum(r.get("status") == "error" for r in rows),
        "timeouts": sum(r.get("status") == "timeout" for r in rows),
        "truncated": sum(r.get("finish_reason") == "length" for r in ok),
        "window_s": round(window_s, 3) if window_s else None,
        "ok_requests_per_s": round(len(ok) / window_s, 3) if window_s else None,
        "output_tokens_per_s": round(out_tokens / window_s, 1) if window_s else None,
        "ttft_s": dist(r.get("ttft_s") for r in ok),
        "e2e_s": dist(r.get("e2e_s") for r in ok),
        "tpot_s": dist(tpot(r.get("e2e_s"), r.get("ttft_s"), r.get("output_tokens")) for r in ok),
        "chunk_gap_s": dist(r.get("mean_chunk_gap_s") for r in ok),
        "correct_rate": round(sum(bool(r.get("correct")) for r in ok) / len(ok), 4) if ok else None,
        "parse_ok_rate": round(sum(bool(r.get("parse_ok")) for r in ok) / len(ok), 4) if ok else None,
    }
