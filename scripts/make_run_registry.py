"""Build the run registry (docs/RUNS.md + docs/runs.json) from the run records on the laptop.

    uv run python scripts/make_run_registry.py

Reads every job folder downloaded from Modal (artifacts/modal/jobs/*) and Kaggle
(artifacts/kaggle/jobs/*). For each run it lists stage, status, code version, config, data
(mixture counts, pair/prompt files with digests), parent checkpoint, steps, peak memory, GPU time,
estimated cost, the headline scores, and where every file lives in the HF model repo. Nothing is
typed by hand, so every number traces back to a record.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HF = "hf:"  # relative location in the project's HF model repo (repo id kept out of committed files)


def load(p: Path) -> dict:
    return json.loads(p.read_text())


def headline(metrics_path: Path) -> dict:
    s = load(metrics_path)["slices"]

    def v(*ks):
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
        "n": v("all", "n") if False else s["all"]["n"],
    }


def collect() -> list[dict]:
    entries = []
    for platform, base in (("modal-L4", ROOT / "artifacts/modal/jobs"), ("kaggle-T4", ROOT / "artifacts/kaggle/jobs")):
        for job_dir in sorted(p for p in base.glob("*") if p.is_dir()):
            job = job_dir.name
            jrec = (
                load(job_dir / "job.json")
                if (job_dir / "job.json").exists()
                else (load(job_dir / "job_status.json") if (job_dir / "job_status.json").exists() else {})
            )
            for run_dir in sorted((job_dir / "runs").glob("*")) if (job_dir / "runs").exists() else []:
                e: dict = {"platform": platform, "job": job, "run": run_dir.name, "hf_run": f"{HF}/runs/{run_dir.name}"}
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
                        "job": job,
                        "gpu_seconds": jrec["gpu_seconds"],
                        "usd_estimate": jrec.get("usd_estimate"),
                        "steps": jrec.get("steps"),
                        "note": jrec.get("cost_note"),
                    }
                )
    return entries


def fmt(x, nd=3):
    return "—" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def main() -> None:
    entries = collect()

    def without_costs(x):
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
        data = (
            f"{sum(d['train_mixture'].values()):,} SFT items"
            if d.get("train_mixture")
            else f"{d['pairs']:,} DPO pairs"
            if d.get("pairs")
            else f"{d.get('prompts', 0):,} GRPO prompts"
            if "prompts" in d
            else "—"
        )
        parent = Path(str(e["parent"])).parent.name if e.get("parent") and e["parent"] != "None" else "base"
        lines.append(
            f"| [{e['run']}]({e['hf_run']}) | {e['stage']} | {e['platform']} | {e['status']} | {e['git_sha']} | "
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
    lines += ["", "## GPU time (Modal jobs)", "", "| Job | GPU seconds | GPU hours |", "|---|---|---|"]
    total_s = 0.0
    cost_lines = [
        "# Modal cost per job (private: not committed)",
        "",
        "| Job | GPU seconds | Est. USD |",
        "|---|---|---|",
    ]
    total_usd = 0.0
    for e in entries:
        if e.get("kind") == "job":
            total_s += e["gpu_seconds"]
            total_usd += e["usd_estimate"] or 0
            lines.append(f"| {e['job']} | {e['gpu_seconds']:,.0f} | {e['gpu_seconds'] / 3600:.2f} |")
            cost_lines.append(f"| {e['job']} | {e['gpu_seconds']:,.0f} | {fmt(e['usd_estimate'])} |")
    lines += [
        f"| **Total recorded** | **{total_s:,.0f}** | **{total_s / 3600:.2f}** |",
        "",
        "Recorded GPU time comes from each GPU step's own record. Steps that ran before step records existed, "
        "or were cancelled mid-run, are not in this total: the first 15 minutes of training of "
        "`sft-full-20261220T124903Z-f444c73` (cancelled at step 200) and its two base scorings (850 s).",
        "",
    ]
    cost_lines.append(f"| **Total recorded** | **{total_s:,.0f}** | **{total_usd:.2f}** |")
    private = ROOT / "artifacts" / "costs.md"  # gitignored; uploaded only to the private HF repo
    private.parent.mkdir(parents=True, exist_ok=True)
    private.write_text("\n".join(cost_lines) + "\n")
    (docs / "RUNS.md").write_text("\n".join(lines))
    print(
        f"{sum(e.get('kind') == 'train' for e in entries)} training, {sum(e.get('kind') == 'eval' for e in entries)} "
        f"eval, {sum(e.get('kind') == 'sample' for e in entries)} sampling runs"
    )


if __name__ == "__main__":
    main()
