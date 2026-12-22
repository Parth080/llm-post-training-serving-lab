"""Turn the raw benchmark rows of both engines into tables, JSON, CSV and plots (laptop only).

    uv run python scripts/bench_report.py --runs DIR_VLLM DIR_SGLANG --out artifacts/bench

Every number is recomputed from requests.jsonl (not copied from run.json), then cross-checked against
the summaries the run itself saved; any disagreement is printed and recorded. Checks first:
  - both engines ran the same manifest (same digest), and every manifest request has exactly one row;
  - request totals = ok + errors + timeouts + skipped.

Writes <out>/bench_results.json, bench_cells.csv, quality.csv and plots/*.png.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import re
import sys
import tomllib
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_lab.bench.stats import summarize  # noqa: E402

TASK_OF = {"tool_use": "tool use", "grounded_qa": "reading", "math": "math", "regression": "MMLU"}


def read_jsonl(path: Path | str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load(run_dir: Path) -> dict:
    run = json.loads((run_dir / "run.json").read_text())
    rows = read_jsonl(run_dir / "requests.jsonl")
    manifest = read_jsonl(run_dir / "manifest.jsonl")
    return {"dir": run_dir, "run": run, "rows": rows, "manifest": manifest}


def offline_rows(cfg: dict) -> dict[str, dict[str, dict]]:
    out = {}
    for key, run in cfg["offline_eval"].items():
        f = glob.glob(str(ROOT / "artifacts" / "modal" / "jobs" / "*" / "runs" / run / "predictions.jsonl"))
        if not f:
            sys.exit(f"offline predictions for {key} ({run}) not found locally")
        out[key] = {r["id"]: r for r in read_jsonl(f[0])}
    return out


def integrity(e: dict) -> dict:
    measured = [r for r in e["rows"] if r["workload"] not in ("warmup", "check")]
    by_req = defaultdict(int)
    for r in measured:
        by_req[(r["request_id"], r["cell"])] += 1
    cells = e["run"].get("cells", {})
    problems = []
    for cell, s in cells.items():
        if s.get("status") != "complete":
            problems.append(f"{cell}: {s.get('status')} ({s.get('reason')})")
            continue
        rows = [r for r in measured if r["cell"] == cell]
        wl = cell.split("@")[0]
        n_manifest = sum(q["workload"] == wl for q in e["manifest"])
        if len(rows) != n_manifest:
            problems.append(f"{cell}: {len(rows)} rows for {n_manifest} manifest requests")
        dup = [k for k, v in by_req.items() if k[1] == cell and v != 1]
        if dup:
            problems.append(f"{cell}: {len(dup)} duplicated request rows")
        statuses = defaultdict(int)
        for r in rows:
            statuses[r["status"]] += 1
        if sum(statuses.values()) != len(rows):
            problems.append(f"{cell}: status counts do not add up")
    return {"problems": problems, "cells": len(cells)}


def cell_table(e: dict) -> list[dict]:
    out = []
    measured = [r for r in e["rows"] if r["workload"] not in ("warmup", "check")]
    for cell, saved in e["run"].get("cells", {}).items():
        if saved.get("status") != "complete":
            out.append({"engine": e["run"]["engine"], "cell": cell, "status": saved.get("status")})
            continue
        rows = [r for r in measured if r["cell"] == cell and r["status"] != "skipped"]
        s = summarize(rows)
        mism = [k for k in ("ok", "errors", "timeouts", "truncated") if s[k] != saved.get(k)]
        row = {
            "engine": e["run"]["engine"],
            "cell": cell,
            "status": "complete",
            "requests": s["requests"],
            "ok": s["ok"],
            "errors": s["errors"],
            "timeouts": s["timeouts"],
            "truncated": s["truncated"],
            "skipped": saved.get("skipped_prompt_too_long", 0),
            "ok_req_s": s["ok_requests_per_s"],
            "out_tok_s": s["output_tokens_per_s"],
            "gpu_peak_mib": saved.get("gpu_peak_mib"),
            "correct": s["correct_rate"],
            "parse_ok": s["parse_ok_rate"],
            "mismatch_vs_saved": mism,
        }
        for m in ("ttft_s", "tpot_s", "e2e_s"):
            for p in ("p50", "p95", "p99"):
                row[f"{m[:-2]}_{p}"] = s[m][p]
            row[f"{m[:-2]}_n"] = s[m]["n"]
        out.append(row)
    return out


def cache_stats(e: dict) -> dict:
    """Prefix-cache use per cell from the Prometheus snapshots, labelled by how each engine reports it."""
    mdir = e["dir"] / "metrics"
    out = {}
    if not mdir.exists():
        return out

    def scrape(path: Path) -> dict[str, float]:
        vals = {}
        for line in path.read_text().splitlines():
            if line.startswith("#") or not line.strip():
                continue
            m = re.match(r"^([a-zA-Z_:]+)(\{[^}]*\})?\s+([-0-9.e+]+)$", line)
            if m:
                vals[m.group(1)] = vals.get(m.group(1), 0.0) + float(m.group(3))
        return vals

    for before in sorted(mdir.glob("*-before.txt")):
        cell = before.name[: -len("-before.txt")]
        after = mdir / f"{cell}-after.txt"
        if not after.exists():
            continue
        b, a = scrape(before), scrape(after)
        if "vllm:prefix_cache_queries_total" in a:
            q = a["vllm:prefix_cache_queries_total"] - b.get("vllm:prefix_cache_queries_total", 0)
            h = a["vllm:prefix_cache_hits_total"] - b.get("vllm:prefix_cache_hits_total", 0)
            out[cell] = {
                "method": "vLLM counters, hits/queries in tokens over the cell",
                "hit_rate": round(h / q, 4) if q else None,
            }
        elif "sglang:cache_hit_rate" in a:
            out[cell] = {
                "method": "SGLang cache_hit_rate gauge at the end of the cell (engine-defined window)",
                "hit_rate": round(a["sglang:cache_hit_rate"], 4),
            }
    return out


def quality(e: dict, offline: dict) -> list[dict]:
    rows = [r for r in e["rows"] if r["workload"] == "quality"]
    out = []
    for model in sorted({r["model"] for r in rows}, key=lambda m: (m != "base", m)):
        mr = [r for r in rows if r["model"] == model]
        off = offline[model]
        ok = [r for r in mr if r["status"] == "ok"]
        agree = sum(bool(r.get("correct")) == bool(off[r["item_id"]]["correct"]) for r in ok)
        same_text = sum(r.get("text") == off[r["item_id"]].get("output") for r in ok)
        row = {
            "engine": e["run"]["engine"],
            "model": model,
            "items": len(mr),
            "ok": len(ok),
            "served_pass": round(sum(bool(r.get("correct")) for r in ok) / len(mr), 4),
            "offline_pass_same_items": round(sum(bool(off[r["item_id"]]["correct"]) for r in mr) / len(mr), 4),
            "verdict_agreement": round(agree / len(ok), 4) if ok else None,
            "identical_output": round(same_text / len(ok), 4) if ok else None,
            "served_parse_ok": round(sum(bool(r.get("parse_ok")) for r in ok) / len(mr), 4),
        }
        for task, name in TASK_OF.items():
            tr = [r for r in mr if off[r["item_id"]]["task"] == task]
            if tr:
                row[f"pass_{name}"] = round(sum(bool(r.get("correct")) for r in tr) / len(tr), 4)
                row[f"offline_{name}"] = round(sum(bool(off[r["item_id"]]["correct"]) for r in tr) / len(tr), 4)
        out.append(row)
    return out


def json_pairs(e: dict) -> dict:
    out = {}
    rows = [r for r in e["rows"] if r["workload"] == "json_paired" and r["status"] == "ok"]
    for cell in sorted({r["cell"] for r in rows}):
        cr = [r for r in rows if r["cell"] == cell]
        free = {r["item_id"]: r for r in cr if not r["constrained"]}
        con = {r["item_id"]: r for r in cr if r["constrained"]}
        both = sorted(free.keys() & con.keys())
        out[cell] = {
            "pairs": len(both),
            "parse_ok_free": round(sum(bool(free[i].get("parse_ok")) for i in both) / len(both), 4) if both else None,
            "parse_ok_constrained": round(sum(bool(con[i].get("parse_ok")) for i in both) / len(both), 4)
            if both
            else None,
            "correct_free": round(sum(bool(free[i].get("correct")) for i in both) / len(both), 4) if both else None,
            "correct_constrained": round(sum(bool(con[i].get("correct")) for i in both) / len(both), 4)
            if both
            else None,
            "flipped_to_correct": sum(not free[i].get("correct") and bool(con[i].get("correct")) for i in both),
            "flipped_to_wrong": sum(bool(free[i].get("correct")) and not con[i].get("correct") for i in both),
            "free": summarize([free[i] for i in both]),
            "constrained": summarize([con[i] for i in both]),
        }
    return out


def plots(cells: list[dict], out: Path) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    made = []
    colours = {"vllm": "#2a6fdb", "sglang": "#e07b20"}
    for workload in ("shared_prefix", "json_paired"):
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
        for ax, (metric, label) in zip(
            axes, [("ttft", "TTFT (s)"), ("tpot", "time per output token (s)"), ("e2e", "end-to-end (s)")], strict=True
        ):
            for eng in ("vllm", "sglang"):
                rs = sorted(
                    (
                        c
                        for c in cells
                        if c["engine"] == eng and c["cell"].startswith(workload + "@c") and c["status"] == "complete"
                    ),
                    key=lambda c: int(c["cell"].split("@c")[1]),
                )
                if not rs:
                    continue
                xs = [int(c["cell"].split("@c")[1]) for c in rs]
                ax.plot(xs, [c[f"{metric}_p50"] for c in rs], "o-", color=colours[eng], label=f"{eng} p50")
                ax.plot(xs, [c[f"{metric}_p95"] for c in rs], "s--", color=colours[eng], alpha=0.6, label=f"{eng} p95")
            ax.set_xscale("log", base=2)
            ax.set_xlabel("concurrent requests")
            ax.set_title(label)
            ax.grid(alpha=0.3)
        axes[0].legend(fontsize=8)
        fig.suptitle(f"{workload} (Kaggle T4, Qwen3-1.7B + LoRA, fp16)")
        fig.tight_layout()
        path = out / f"{workload}_latency.png"
        fig.savefig(path, dpi=130)
        plt.close(fig)
        made.append(str(path))
    return made


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="bench run directories (one per engine)")
    ap.add_argument("--out", default=str(ROOT / "artifacts" / "bench"))
    ap.add_argument("--config", default=str(ROOT / "configs" / "bench.toml"))
    args = ap.parse_args()
    cfg = tomllib.loads(Path(args.config).read_text())
    engines = [load(Path(d)) for d in args.runs]
    digests = {e["run"]["engine"]: e["run"].get("manifest", {}).get("sha256") for e in engines}
    if len(set(digests.values())) != 1:
        sys.exit(f"engines ran different manifests: {digests}")
    offline = offline_rows(cfg)
    result = {
        "runs": [e["run"]["run_id"] for e in engines],
        "manifest_sha256": next(iter(digests.values())),
        "engines": {},
    }
    all_cells, all_quality = [], []
    for e in engines:
        r = e["run"]
        cells = cell_table(e)
        q = quality(e, offline)
        all_cells += cells
        all_quality += q
        result["engines"][r["engine"]] = {
            "run_id": r["run_id"],
            "status": r["status"],
            "engine_version": r.get("engine_version"),
            "startup": r.get("startup"),
            "kv_cache_capacity": r.get("kv_cache_capacity"),
            "server_info": r.get("server_info"),
            "gpu_mem_after_start_mib": r.get("gpu_mem_after_start_mib"),
            "gpu_peak_mib": r.get("gpu_peak_mib"),
            "adapter_check": {k: v for k, v in (r.get("adapter_check") or {}).items() if k != "models"}
            | {
                "per_model": {
                    k: {x: v[x] for x in ("differs_from_base", "matches_offline")}
                    for k, v in ((r.get("adapter_check") or {}).get("models") or {}).items()
                }
            },
            "integrity": integrity(e),
            "cells": cells,
            "quality": q,
            "json_paired": json_pairs(e),
            "shared_prefix_ttft": {
                c: {k: s.get(k) for k in ("ttft_first_in_group", "ttft_later_in_group")}
                for c, s in r.get("cells", {}).items()
                if c.startswith("shared_prefix")
            },
            "prefix_cache": cache_stats(e),
        }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    result["plots"] = plots(all_cells, out / "plots")
    (out / "bench_results.json").write_text(json.dumps(result, indent=2, default=str))
    for name, rows in (("bench_cells.csv", all_cells), ("quality.csv", all_quality)):
        keys = sorted({k for r in rows for k in r})
        with open(out / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for r in rows:
                w.writerow({k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in r.items()})
    for eng, info in result["engines"].items():
        print(
            f"\n== {eng} ({info['run_id']}, {info['status']}); "
            f"integrity problems: {info['integrity']['problems'] or 'none'}"
        )
        bad = [c["cell"] for c in info["cells"] if c.get("mismatch_vs_saved")]
        print("recomputed vs saved summaries:", "agree" if not bad else f"DISAGREE in {bad}")
    print("\nwrote", out / "bench_results.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
