"""Build the run registry (docs/RUNS.md + docs/runs.json) from the downloaded run records (CPU only).

    uv run python scripts/make_run_registry.py

Reads every job folder downloaded from Modal (artifacts/modal/jobs/*) and Kaggle
(artifacts/kaggle/jobs/*). For each run it lists stage, status, platform and GPU, code version,
config, data (mixture counts, pair/prompt files with digests), parent checkpoint, steps, peak memory,
GPU time, the headline scores, and where every file lives in the HF model repo. Nothing is typed by
hand, so every number traces back to a record.

Costs: runs.json and RUNS.md carry GPU time only (any `usd*` field is stripped). When job records
include a cost estimate, a per-job table is written to artifacts/costs.md, which is gitignored.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
HF = "hf:"  # relative location in the project's HF model repo (repo id kept out of committed files)
# Folder of downloaded job records per platform (written by scripts/modal_app.py and scripts/kaggle/launch.py).
JOB_ROOTS = (("modal", ROOT / "artifacts" / "modal" / "jobs"), ("kaggle", ROOT / "artifacts" / "kaggle" / "jobs"))
COSTS_FILE = ROOT / "artifacts" / "costs.md"  # gitignored: dollar figures never go into tracked files


def load(p: Path) -> dict[str, Any]:
    return json.loads(p.read_text())


def headline(metrics_path: Path) -> dict[str, Any]:
    """The registry's score columns from an evaluate.py metrics.json (None where a slice is absent)."""
    s = load(metrics_path)["slices"]

    def v(*ks: str) -> Any:
        x = s
        for k in ks:
            x = x.get(k) if isinstance(x, dict) else None
        return x.get("value") if isinstance(x, dict) else x

    return {
        "overall": v("all", "pass_rate"),
        "json_parse": v("all", "parse_ok_rate"),
        "tool_call_acc": v("task:tool_use", "tool_call_accuracy"),
        "gsm8k": v("task:math", "pass_rate"),
        "squad_pass": v("task:grounded_qa", "pass_rate"),
        "squad_unans_recall": v("source:squad2-dev", "abstention", "unanswerable_recall"),
        "squad_false_refusal": v("source:squad2-dev", "abstention", "false_refusal_rate"),
        "mmlu": v("task:regression", "pass_rate"),
        "n": s["all"]["n"],
    }


def collect() -> list[dict[str, Any]]:
    """One entry per run (train, eval, sample, bench) plus one per job with recorded GPU time."""
    entries = []
    for platform, base in JOB_ROOTS:
        for job_dir in sorted(p for p in base.glob("*") if p.is_dir()):
            job = job_dir.name
            jrec = (
                load(job_dir / "job.json")
                if (job_dir / "job.json").exists()
                else (load(job_dir / "job_status.json") if (job_dir / "job_status.json").exists() else {})
            )
            for run_dir in sorted((job_dir / "runs").glob("*")) if (job_dir / "runs").exists() else []:
                e: dict[str, Any] = {
                    "platform": platform,
                    "gpu": jrec.get("gpu"),  # Modal job records name the GPU; otherwise the run's device below
                    "job": job,
                    "run": run_dir.name,
                    "hf_run": f"{HF}/runs/{run_dir.name}",
                }
                train_runs = sorted(run_dir.glob("run-*.json"))
                if (run_dir / "metrics.json").exists():
                    r = load(run_dir / "run.json")
                    e.update(
                        {
                            "kind": "eval",
                            "stage": r.get("stage"),
                            "mode": r.get("mode"),
                            "status": r.get("status"),
                            "git_sha": (r.get("git_sha") or "")[:7],
                            "adapter": r.get("adapter"),
                            "per_source": r.get("per_source"),
                            "n_items": r.get("n_items"),
                            "eval_set": (r.get("eval_manifest") or {}).get("version"),
                            "generate_seconds": r.get("generate_seconds"),
                            "headline": headline(run_dir / "metrics.json"),
                        }
                    )
                elif train_runs:
                    last = load(train_runs[-1])
                    first = load(train_runs[0])
                    data = last.get("data") or {}
                    e.update(
                        {
                            "kind": "train",
                            "stage": last.get("stage"),
                            "status": last.get("status"),
                            "git_sha": ((last.get("identity") or {}).get("git_sha") or "")[:7],
                            "config_file": last.get("config_file") or (last.get("config") or {}).get("name"),
                            "parent": last.get("parent_checkpoint"),
                            "global_step": last.get("global_step"),
                            "invocations": len(train_runs),
                            "resumed_from": last.get("resumed_from"),
                            "peak_vram_gib": last.get("peak_vram_gib"),
                            "train_seconds": last.get("train_seconds"),
                            "precision": last.get("precision"),
                            "lora": last.get("lora"),
                            "data": {
                                k: data[k]
                                for k in (
                                    "train_mixture",
                                    "validation_mixture",
                                    "train_tokens",
                                    "train_supervised_tokens",
                                    "pairs",
                                    "pairs_sha256",
                                    "by_category",
                                    "prompt_mixture",
                                    "prompts",
                                    "dropped_too_long",
                                )
                                if k in data
                            },
                            # SFT drops over-long examples, so fewer are trained on than the mixture samples.
                            "train_examples": (data.get("train") or {}).get("kept"),
                            "final_eval_loss": (last.get("final_eval") or {}).get("eval_loss"),
                            "reference": last.get("reference_method") or (last.get("kl") or {}).get("reference"),
                            "first_started_utc": first.get("started_utc"),
                        }
                    )
                elif (run_dir / "samples.jsonl").exists():
                    r = load(run_dir / "run.json")
                    e.update(
                        {
                            "kind": "sample",
                            "stage": "sample",
                            "status": r.get("status"),
                            "adapter": r.get("adapter"),
                            "n_prompts": r.get("n_prompts"),
                            "prompt_mixture": r.get("prompt_mixture"),
                            "generated_tokens": r.get("generated_tokens"),
                        }
                    )
                elif (run_dir / "run.json").exists() and (r := load(run_dir / "run.json")).get("stage") == "bench":
                    e.update(
                        kind="bench",
                        stage="serving-followup" if r.get("followup") else "serving",
                        status=r.get("status"),
                        job_status=jrec.get("result"),
                        engine=r.get("engine"),
                        git_sha=(r.get("git_sha") or "")[:7],
                        manifest=r.get("manifest"),
                        cells=r.get("cells"),
                    )
                else:
                    continue
                if not e["gpu"]:
                    device_record = train_runs[-1] if train_runs else run_dir / "run.json"
                    e["gpu"] = load(device_record).get("device") if device_record.exists() else None
                pub = jrec.get("published") or {}
                if pub.get("adapter") and e.get("kind") == "train":
                    e["hf_adapter"] = f"{HF}/{pub['adapter']}"
                if pub.get("checkpoint") and e.get("kind") == "train":
                    e["hf_checkpoint"] = f"{HF}/{pub['checkpoint']}"
                entries.append(e)
            if jrec.get("gpu_seconds") is not None:
                entries.append(
                    {
                        "kind": "job",
                        "platform": platform,
                        "gpu": jrec.get("gpu"),
                        "job": job,
                        "gpu_seconds": jrec["gpu_seconds"],
                        "usd_estimate": jrec.get("usd_estimate"),
                        "steps": jrec.get("steps"),
                        "note": jrec.get("cost_note"),
                    }
                )
    return entries


def fmt(x: Any, nd: int = 3) -> str:
    return "—" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def where(e: dict[str, Any]) -> str:
    """Platform plus GPU when known, e.g. "modal (L4)"."""
    return f"{e['platform']} ({e['gpu']})" if e.get("gpu") else e["platform"]


def write_costs(jobs: list[dict[str, Any]]) -> bool:
    """Per-job cost estimates to the gitignored COSTS_FILE, only for jobs whose record has one."""
    priced = [e for e in jobs if e.get("usd_estimate") is not None]
    if not priced:
        return False
    lines = [
        "# Estimated GPU cost per job (local only: this file is gitignored)",
        "",
        "| Job | GPU seconds | Est. USD |",
        "|---|---|---|",
        *(f"| {e['job']} | {e['gpu_seconds']:,.0f} | {fmt(e['usd_estimate'])} |" for e in priced),
        f"| **Total ({len(priced)} of {len(jobs)} jobs priced)** | **{sum(e['gpu_seconds'] for e in priced):,.0f}** | "
        f"**{sum(e['usd_estimate'] for e in priced):.2f}** |",
    ]
    COSTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    COSTS_FILE.write_text("\n".join(lines) + "\n")
    return True


def main() -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    entries = collect()
    if not entries:
        raise SystemExit("no run records under artifacts/modal/jobs or artifacts/kaggle/jobs: download the jobs first")

    def without_costs(x: Any) -> Any:
        if isinstance(x, dict):
            return {k: without_costs(v) for k, v in x.items() if "usd" not in k.lower()}
        if isinstance(x, list):
            return [without_costs(v) for v in x]
        return x

    docs = ROOT / "docs"
    docs.mkdir(exist_ok=True)
    (docs / "runs.json").write_text(json.dumps(without_costs(entries), indent=1, default=str) + "\n")
    lines = [
        "# Run registry",
        "",
        "Generated by `scripts/make_run_registry.py` from the run records; do not edit by hand. Every run's files "
        "(run manifests, logs, predictions, metrics) are in the HF model repo under `runs/<run>`; adapters under "
        "`adapters/<run>`; checkpoints under `checkpoints/<run>`; Modal job records under `modal-jobs/<job>`.",
        "",
        "## Training runs",
        "",
        "| Run | Stage | Platform | Status | Code | Steps | Parent | Data | Peak VRAM | Final eval loss |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for e in entries:
        if e.get("kind") != "train":
            continue
        d = e.get("data") or {}
        sampled = sum(d["train_mixture"].values()) if d.get("train_mixture") else None
        data = (
            f"{e['train_examples']:,} SFT examples ({sampled:,} sampled)"
            if sampled and e.get("train_examples") is not None
            else f"{sampled:,} SFT items sampled"
            if sampled
            else f"{d['pairs']:,} DPO pairs"
            if d.get("pairs")
            else f"{d.get('prompts', 0):,} GRPO prompts"
            if "prompts" in d
            else "—"
        )
        parent = Path(str(e["parent"])).parent.name if e.get("parent") and e["parent"] != "None" else "base"
        lines.append(
            f"| [{e['run']}]({e['hf_run']}) | {e['stage']} | {where(e)} | {e['status']} | {e['git_sha']} | "
            f"{fmt(e.get('global_step'))} | {parent} | {data} | {fmt(e.get('peak_vram_gib'), 1)} GiB | "
            f"{fmt(e.get('final_eval_loss'))} |"
        )
    lines += ["", "### Training data per run", ""]
    for e in entries:
        if e.get("kind") == "train" and e.get("data"):
            lines.append(f"- **{e['run']}**: `{json.dumps(e['data'], default=str)}`")
    lines += [
        "",
        "## Evaluation runs",
        "",
        "| Run | Stage | Mode | Items | Overall | JSON | Tool acc | GSM8K | SQuAD | Unans recall | False refusal"
        " | MMLU |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for e in entries:
        if e.get("kind") != "eval":
            continue
        h = e["headline"]
        lines.append(
            f"| [{e['run']}]({e['hf_run']}) | {e['stage']} | {e['mode']} | {h['n']} | {fmt(h['overall'])} | "
            f"{fmt(h['json_parse'])} | {fmt(h['tool_call_acc'])} | {fmt(h['gsm8k'])} | {fmt(h['squad_pass'])} | "
            f"{fmt(h['squad_unans_recall'])} | {fmt(h['squad_false_refusal'])} | {fmt(h['mmlu'])} |"
        )
    lines += [
        "",
        "## Serving runs",
        "",
        "| Run | Engine | Experiment | Run status | Job status | Code |",
        "|---|---|---|---|---|---|",
    ]
    for e in entries:
        if e.get("kind") == "bench":
            lines.append(
                f"| [{e['run']}]({e['hf_run']}) | {e['engine']} | {e['stage']} | {fmt(e['status'])} | "
                f"{fmt(e['job_status'])} | {e['git_sha']} |"
            )
    lines += ["", "## Sampling runs", ""]
    for e in entries:
        if e.get("kind") == "sample":
            lines.append(
                f"- [{e['run']}]({e['hf_run']}): {e['n_prompts']:,} prompts, {e['generated_tokens']:,} tokens "
                f"generated, mixture `{json.dumps(e['prompt_mixture'])}`"
            )
    jobs = [e for e in entries if e.get("kind") == "job"]
    lines += [
        "",
        "## GPU time per job",
        "",
        "| Job | Platform | GPU seconds | GPU hours | Note |",
        "|---|---|---|---|---|",
        *(
            f"| {e['job']} | {where(e)} | {e['gpu_seconds']:,.0f} | {e['gpu_seconds'] / 3600:.2f} | {fmt(e['note'])} |"
            for e in jobs
        ),
    ]
    total_s = sum(e["gpu_seconds"] for e in jobs)
    lines += [
        f"| **Total recorded** | | **{total_s:,.0f}** | **{total_s / 3600:.2f}** | |",
        "",
        "Recorded GPU time comes from each GPU step's own record. A step that was cancelled mid-run, or ran "
        "before step records existed, has no record and is not in this total.",
        "",
    ]
    (docs / "RUNS.md").write_text("\n".join(lines))
    wrote_costs = write_costs(jobs)
    print(
        f"{sum(e.get('kind') == 'train' for e in entries)} training, {sum(e.get('kind') == 'eval' for e in entries)} "
        f"eval, {sum(e.get('kind') == 'sample' for e in entries)} sampling runs"
        + (f"; cost estimates in {COSTS_FILE.relative_to(ROOT)}" if wrote_costs else "")
    )


if __name__ == "__main__":
    main()
