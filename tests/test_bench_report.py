"""bench_report: the integrity checks catch broken runs, and any problem makes the script exit nonzero."""

from __future__ import annotations

import json
import sys

import pytest
from tests.script_loader import load_script

from llm_lab.bench import workloads as W
from llm_lab.bench.stats import summarize

report = load_script("scripts/bench_report.py", "bench_report")

CONFIG = """
[quality]
concurrency = 4
[shared_prefix]
concurrency = [1, 8]
[json_paired]
concurrency = [1, 8]
[offline_eval]
base = "eval-base"
"""
CFG = {"quality": {"concurrency": 4}, "shared_prefix": {"concurrency": [1, 8]}, "json_paired": {"concurrency": [1, 8]}}
WORKLOAD_OF = {"quality@c4": "quality", "burst@open": "burst"} | {
    f"{w}@c{c}": w for w in ("shared_prefix", "json_paired") for c in (1, 8)
}


def manifest() -> list[W.Request]:
    reqs = [W.Request(f"warmup/{i}", "warmup", f"gsm8k-test/{i}", "base") for i in range(2)]
    for workload in ("quality", "shared_prefix", "json_paired", "burst"):
        reqs += [W.Request(f"{workload}/{i}", workload, f"gsm8k-test/{i}", "base") for i in range(3)]
    return reqs


def make_run(engine: str) -> dict:
    """An in-memory run that passes every check: one ok row per manifest request in every planned cell."""
    reqs = manifest()
    rows, cells = [], {}
    for cell, workload in WORKLOAD_OF.items():
        cell_rows = [
            {
                **q.to_dict(),
                "cell": cell,
                "status": "ok",
                "t_send": 0.0,
                "t_done": 1.0,
                "ttft_s": 0.1,
                "e2e_s": 1.0,
                "output_tokens": 5,
                "finish_reason": "stop",
                "correct": True,
                "parse_ok": True,
                "text": "x",
            }
            for q in reqs
            if q.workload == workload
        ]
        rows += cell_rows
        cells[cell] = summarize(cell_rows) | {
            "status": "complete",
            "skipped_prompt_too_long": 0,
            "cache_flush": {"endpoint": "/flush", "http": 200, "body": ""},
        }
    rows += [{**q.to_dict(), "cell": "warmup:x", "status": "ok"} for q in reqs if q.workload == "warmup"]
    run = {
        "run_id": f"bench-{engine}-smoke",
        "engine": engine,
        "status": "complete",
        "smoke": False,
        "cells": cells,
        "manifest": {"sha256": W.manifest_digest(reqs)},
    }
    return {"dir": None, "run": run, "rows": rows, "manifest": [q.to_dict() for q in reqs]}


def test_clean_run_has_no_problems():
    assert report.integrity(make_run("vllm"), CFG)["problems"] == []
    assert report.check_runs([make_run("vllm"), make_run("sglang")]) == []


def breaks(mutate) -> list[str]:
    e = make_run("vllm")
    mutate(e)
    return report.integrity(e, CFG)["problems"]


def test_unknown_status_is_a_problem():
    def mutate(e):
        next(r for r in e["rows"] if r["cell"] == "quality@c4")["status"] = "weird"

    problems = breaks(mutate)
    assert any("unknown statuses {'weird': 1}" in p for p in problems)
    assert any("does not add up to 3" in p for p in problems)


def test_missing_and_duplicated_rows_are_problems():
    def drop(e):
        e["rows"].remove(next(r for r in e["rows"] if r["cell"] == "burst@open"))

    def duplicate(e):
        e["rows"].append(dict(next(r for r in e["rows"] if r["cell"] == "json_paired@c8")))

    assert any("burst@open: 1 manifest requests have no row" in p for p in breaks(drop))
    assert any("json_paired@c8: 1 requests have more than one row" in p for p in breaks(duplicate))


def test_saved_summary_disagreeing_with_rows_is_a_problem():
    def mutate(e):
        e["run"]["cells"]["shared_prefix@c1"]["errors"] = 2

    assert any("shared_prefix@c1: recomputed ['errors']" in p for p in breaks(mutate))


def test_missing_skipped_or_unflushed_cells_are_problems():
    def mutate(e):
        cells = e["run"]["cells"]
        del cells["quality@c4"]
        cells["burst@open"] = {"status": "skipped", "reason": "engine time budget exhausted"}
        cells["json_paired@c1"]["cache_flush"]["http"] = -1

    problems = breaks(mutate)
    assert "quality@c4: missing from run.json" in problems
    assert "quality@c4: has rows but run.json does not list it" in problems
    assert "burst@open: skipped (engine time budget exhausted)" in problems
    assert any("json_paired@c1: prefix-cache flush" in p for p in problems)


def test_check_runs_rejects_unverifiable_or_mismatched_manifests():
    vllm, sglang = make_run("vllm"), make_run("sglang")
    assert "need exactly one run per engine" in report.check_runs([vllm, make_run("vllm")])[0]
    assert "need exactly one run per engine" in report.check_runs([vllm])[0]

    no_digest = make_run("sglang")
    no_digest["run"]["manifest"] = {}
    assert report.check_runs([vllm, no_digest]) == ["sglang: run.json records no manifest digest"]

    tampered = make_run("sglang")
    tampered["manifest"].pop()
    assert "sglang: manifest.jsonl hashes to" in report.check_runs([vllm, tampered])[0]

    other = make_run("sglang")
    other["manifest"].pop()
    other["run"]["manifest"]["sha256"] = W.manifest_digest([W.Request(**q) for q in other["manifest"]])
    assert "engines ran different manifests" in report.check_runs([vllm, other])[0]

    followup = make_run("sglang")
    followup["run"]["followup"] = True
    assert "follow-up run" in report.check_runs([vllm, followup])[0]
    assert sglang["run"]["manifest"]["sha256"] == vllm["run"]["manifest"]["sha256"]


def write_run(tmp_path, e: dict):
    d = tmp_path / e["run"]["run_id"]
    d.mkdir()
    (d / "run.json").write_text(json.dumps(e["run"]))
    (d / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in e["rows"]))
    (d / "manifest.jsonl").write_text("".join(json.dumps(q) + "\n" for q in e["manifest"]))
    return d


@pytest.mark.parametrize("broken", [False, True])
def test_main_exit_code_follows_integrity(tmp_path, monkeypatch, broken):
    cfg = tmp_path / "bench.toml"
    cfg.write_text(CONFIG)
    offline = tmp_path / "offline" / "job" / "runs" / "eval-base"
    offline.mkdir(parents=True)
    (offline / "predictions.jsonl").write_text(
        "".join(
            json.dumps({"id": f"gsm8k-test/{i}", "correct": True, "task": "math", "output": "x"}) + "\n"
            for i in range(3)
        )
    )
    sglang = make_run("sglang")
    if broken:
        sglang["rows"] = [r for r in sglang["rows"] if r["cell"] != "burst@open"]
    runs = [write_run(tmp_path, make_run("vllm")), write_run(tmp_path, sglang)]
    out = tmp_path / "out"
    argv = ["bench_report.py", "--runs", *map(str, runs), "--out", str(out), "--config", str(cfg)]
    monkeypatch.setattr(sys, "argv", [*argv, "--offline-root", str(tmp_path / "offline")])

    assert report.main() == (1 if broken else 0)
    assert (out / "bench_results.json").exists()  # written either way, for inspection
