"""Turn the raw benchmark rows of both engines into tables, JSON, CSV and plots (laptop only).

    uv run python scripts/bench_report.py --runs DIR_VLLM DIR_SGLANG [--out artifacts/bench]
        [--config configs/bench.toml] [--offline-root artifacts/modal/jobs]

--runs takes exactly two run directories written by scripts/bench_serving.py: one vLLM run and one
SGLang run of the main benchmark (not --followup runs). --offline-root is where the offline evaluation
runs named in [offline_eval] of the config live (`<offline-root>/*/runs/<run>/predictions.jsonl`).

Checks first, and stops with an error if any fails:
  - one vLLM and one SGLang run, both with a recorded manifest digest, and the digests are equal;
  - each manifest.jsonl hashes to the digest its run recorded.
Then every number is recomputed from requests.jsonl (not copied from run.json) and cross-checked:
  - every expected cell exists and completed; every manifest request has exactly one row per cell;
  - every row has a known status (ok, error, timeout, skipped), and ok + error + timeout + skipped
    equals the manifest size of the cell;
  - recomputed ok / error / timeout / truncated counts equal the summaries the run saved.
Outputs are written either way, so problems can be inspected; any problem makes the exit code 1.

Writes <out>/bench_results.json, bench_cells.csv, quality.csv and plots/*.png.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import tomllib
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from bench_serving import cell_plan  # noqa: E402  (the benchmark's own list of cells)
from llm_lab.bench import workloads as W  # noqa: E402
from llm_lab.bench.stats import summarize  # noqa: E402

TASK_OF = {"tool_use": "tool use", "grounded_qa": "reading", "math": "math", "regression": "MMLU"}
ENGINES = ("vllm", "sglang")
# Every status bench_serving.py can write for a measured request.
STATUSES = ("ok", "error", "timeout", "skipped")
# Summary fields that are recomputed from the rows and must equal what the run saved.
CHECKED_SUMMARY_FIELDS = ("ok", "errors", "timeouts", "truncated")


def read_jsonl(path: Path | str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load(run_dir: Path) -> dict:
    run = json.loads((run_dir / "run.json").read_text())
    rows = read_jsonl(run_dir / "requests.jsonl")
    manifest = read_jsonl(run_dir / "manifest.jsonl")
    return {"dir": run_dir, "run": run, "rows": rows, "manifest": manifest}


def check_runs(engines: list[dict]) -> list[str]:
    """Errors that make a comparison meaningless: wrong set of runs, or different or unverifiable manifests."""
    names = [e["run"].get("engine") for e in engines]
    if sorted(names) != sorted(ENGINES):
        return [f"need exactly one run per engine {list(ENGINES)}, got {names}"]
    errors = []
    for e in engines:
        run, name = e["run"], e["run"]["engine"]
        if run.get("followup"):
            errors.append(f"{name}: {run.get('run_id')} is a follow-up run; this report covers the main benchmark")
        recorded = (run.get("manifest") or {}).get("sha256")
        if not recorded:
            errors.append(f"{name}: run.json records no manifest digest")
            continue
        actual = W.manifest_digest([W.Request(**q) for q in e["manifest"]])
        if actual != recorded:
            errors.append(f"{name}: manifest.jsonl hashes to {actual[:12]}, run.json records {recorded[:12]}")
    digests = {e["run"]["engine"]: (e["run"].get("manifest") or {}).get("sha256") for e in engines}
    if not errors and len(set(digests.values())) != 1:
        errors.append(f"engines ran different manifests: {digests}")
    return errors


def offline_rows(cfg: dict, offline_root: Path) -> dict[str, dict[str, dict]]:
    out = {}
    for key, run in cfg["offline_eval"].items():
        found = sorted(offline_root.glob(f"*/runs/{run}/predictions.jsonl"))
        if len(found) != 1:
            sys.exit(f"expected one predictions.jsonl for {key} ({run}) under {offline_root}, found {len(found)}")
        out[key] = {r["id"]: r for r in read_jsonl(found[0])}
    return out


def measured_rows(e: dict) -> list[dict]:
    return [r for r in e["rows"] if r["workload"] != "warmup"]


def integrity(e: dict, cfg: dict) -> dict:
    """Row-level checks of one run against its manifest and the cells the benchmark plans."""
    run, rows = e["run"], measured_rows(e)
    cells = run.get("cells", {})
    expected = [name for name, _, _ in cell_plan(cfg, bool(run.get("smoke")))]
    manifest_ids: dict[str, set[str]] = {}
    for q in e["manifest"]:
        manifest_ids.setdefault(q["workload"], set()).add(q["request_id"])
    problems = [f"{cell}: missing from run.json" for cell in expected if cell not in cells]
    problems += [f"{cell}: not a planned cell" for cell in cells if cell not in expected]
    unlisted = sorted({r["cell"] for r in rows} - set(cells))
    problems += [f"{cell}: has rows but run.json does not list it" for cell in unlisted]
    for cell, saved in cells.items():
        if saved.get("status") != "complete":
            problems.append(f"{cell}: {saved.get('status')} ({saved.get('reason')})")
            continue
        workload = cell.split("@")[0]
        want = manifest_ids.get(workload, set())
        cell_rows = [r for r in rows if r["cell"] == cell]
        ids = Counter(r["request_id"] for r in cell_rows)
        statuses = Counter(r["status"] for r in cell_rows)
        unknown = {s: n for s, n in statuses.items() if s not in STATUSES}
        if unknown:
            problems.append(f"{cell}: unknown statuses {unknown}")
        if sum(statuses[s] for s in STATUSES) != len(want):
            problems.append(f"{cell}: {dict(statuses)} does not add up to {len(want)} manifest requests")
        if dup := sorted(i for i, n in ids.items() if n > 1):
            problems.append(f"{cell}: {len(dup)} requests have more than one row")
        if missing := want - ids.keys():
            problems.append(f"{cell}: {len(missing)} manifest requests have no row")
        if extra := ids.keys() - want:
            problems.append(f"{cell}: {len(extra)} rows are not in the manifest")
        if (saved_skipped := saved.get("skipped_prompt_too_long", 0)) != statuses["skipped"]:
            problems.append(f"{cell}: run.json says {saved_skipped} skipped, rows say {statuses['skipped']}")
        if (flush := saved.get("cache_flush") or {}).get("http") != 200:
            problems.append(f"{cell}: prefix-cache flush before the cell failed ({flush})")
        recomputed = summarize([r for r in cell_rows if r["status"] != "skipped"])
        if diff := [k for k in CHECKED_SUMMARY_FIELDS if recomputed[k] != saved.get(k)]:
            problems.append(f"{cell}: recomputed {diff} differ from the saved summary")
    return {"problems": problems, "cells": len(cells)}


def cell_table(e: dict) -> list[dict]:
    out = []
    measured = measured_rows(e)
    for cell, saved in e["run"].get("cells", {}).items():
        if saved.get("status") != "complete":
            out.append({"engine": e["run"]["engine"], "cell": cell, "status": saved.get("status")})
            continue
        rows = [r for r in measured if r["cell"] == cell and r["status"] != "skipped"]
        s = summarize(rows)
        mism = [k for k in CHECKED_SUMMARY_FIELDS if s[k] != saved.get(k)]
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
    ap = argparse.ArgumentParser(description="Report and cross-check one vLLM and one SGLang benchmark run.")
    ap.add_argument("--runs", nargs=2, required=True, metavar="RUN_DIR", help="one vLLM and one SGLang run directory")
    ap.add_argument("--out", default=str(ROOT / "artifacts" / "bench"), help="output directory")
    ap.add_argument("--config", default=str(ROOT / "configs" / "bench.toml"), help="benchmark config the runs used")
    ap.add_argument(
        "--offline-root",
        default=str(ROOT / "artifacts" / "modal" / "jobs"),
        help="directory holding the offline evaluation runs (<root>/*/runs/<run>/predictions.jsonl)",
    )
    args = ap.parse_args()
    cfg = tomllib.loads(Path(args.config).read_text())
    engines = [load(Path(d)) for d in args.runs]
    if errors := check_runs(engines):
        sys.exit("refusing to compare these runs:\n  " + "\n  ".join(errors))
    engines.sort(key=lambda e: ENGINES.index(e["run"]["engine"]))
    offline = offline_rows(cfg, Path(args.offline_root))
    result = {
        "runs": [e["run"]["run_id"] for e in engines],
        "manifest_sha256": engines[0]["run"]["manifest"]["sha256"],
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
            "integrity": integrity(e, cfg),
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
    failed = False
    for eng, info in result["engines"].items():
        problems = info["integrity"]["problems"]
        if info["status"] != "complete":
            problems = [f"run status is {info['status']!r}", *problems]
        failed |= bool(problems)
        print(f"\n== {eng} ({info['run_id']}, {info['status']})")
        print("integrity:", "ok" if not problems else "PROBLEMS\n  " + "\n  ".join(problems))
    print("\nwrote", out / "bench_results.json")
    if failed:
        print("FAILED: integrity problems above; the outputs are written for inspection only", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
