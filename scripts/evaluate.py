"""Evaluate a checkpoint on the frozen eval set with vLLM (offline, greedy, GPU only).

    python scripts/evaluate.py --stage NAME --mode {zero,few} --out-dir DIR
        [--adapter DIR]                  # LoRA adapter to load on the base model (default: base only)
        [--per-source N]                 # smoke runs: at most N items from each source
        [--records-dir DIR]              # default artifacts/data/data-v1/records (scripts/prepare_data.py)
        [--eval-manifest FILE]           # default data/manifests/data-v1/eval-core-v1.json (make_eval_subset.py)
        [--gpu-memory-utilization F]     # vLLM's share of GPU memory (default 0.85)

Decoding settings come from configs/eval.toml. The run id is eval-<stage>-<mode>-<UTC>-<git sha>.
Writes to <out-dir>/<run_id>/:
    predictions.jsonl   one row per item: prompt size, raw output, finish reason, verdict
    metrics.json        slice metrics (metrics/1) with denominators
    metrics.csv         the same, one row per (slice, metric)
    run.json            run manifest: model, adapter, versions, digests, settings, timings, status
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import time
import tomllib
from pathlib import Path

# _common (in this folder) also puts src/ on sys.path for the llm_lab imports.
from _common import DEFAULT_RECORDS_DIR, MAKE_EVAL_SUBSET, ROOT, git_sha, package_versions, records_file, require_file
from llm_lab import metrics
from llm_lab.evaluate import Generation, build_prompts, run_eval, write_jsonl
from llm_lab.records import read_records

# The same pinned base model as every training config.
MODEL = "Qwen/Qwen3-1.7B"
REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
MAX_LORA_RANK = 64  # vLLM reserves LoRA buffers up to this rank; every adapter here is rank 8 or 16
NVIDIA_SMI_TIMEOUT_S = 20
PACKAGES = ("vllm", "torch", "transformers", "xgrammar", "flashinfer-python")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def gpu_mem_used_mib() -> int | None:
    """GPU memory in use on device 0 per nvidia-smi (vLLM runs the model in a child process,
    so the parent's torch counters read 0)."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "-i", "0", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=NVIDIA_SMI_TIMEOUT_S,
        ).stdout
        return int(out.strip().splitlines()[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, help="label for the run id and records, e.g. base, sft, dpo, grpo")
    ap.add_argument("--mode", choices=["zero", "few"], required=True, help="zero-shot or few-shot prompts")
    ap.add_argument("--records-dir", default=str(DEFAULT_RECORDS_DIR), help="records from scripts/prepare_data.py")
    ap.add_argument(
        "--eval-manifest",
        default=str(ROOT / "data" / "manifests" / "data-v1" / "eval-core-v1.json"),
        help="frozen eval ids and few-shot ids from scripts/make_eval_subset.py",
    )
    ap.add_argument("--adapter", default=None, help="path to a LoRA adapter directory")
    ap.add_argument("--per-source", type=int, default=None, help="smoke runs: at most N items from each source")
    ap.add_argument("--out-dir", required=True, help="the run folder is created under this directory")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85, help="vLLM's share of GPU memory")
    args = ap.parse_args()

    cfg = tomllib.loads((ROOT / "configs" / "eval.toml").read_text())
    manifest_path = require_file(args.eval_manifest, MAKE_EVAL_SUBSET)
    manifest = json.loads(manifest_path.read_text())
    record_files = {split: records_file(args.records_dir, split) for split in ("test", "regression", "train")}
    ids = manifest["eval_ids"]
    if args.per_source:
        by_source: dict[str, list[str]] = {}
        for i in sorted(ids, key=lambda x: hashlib.sha256(x.encode()).hexdigest()):
            by_source.setdefault(i.split("/")[0], []).append(i)
        ids = sorted(i for v in by_source.values() for i in v[: args.per_source])
    started = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    sha = git_sha()
    run_id = f"eval-{args.stage}-{args.mode}-{started}-{(sha or 'nogit')[:7]}"
    out = Path(args.out_dir) / run_id
    out.mkdir(parents=True, exist_ok=True)

    run = {
        "run_id": run_id,
        "stage": f"eval-{args.stage}",
        "mode": args.mode,
        "status": "running",
        "started_utc": started,
        "model": {"id": MODEL, "revision": REVISION, "dtype": "float16"},
        "adapter": args.adapter,
        "git_sha": sha,
        "command": sys.argv,
        "eval_manifest": {"path": manifest_path.name, "sha256": sha256(manifest_path), "version": manifest["version"]},
        "decoding": cfg["decoding"],
        "per_source": args.per_source,
        "n_items": len(ids),
    }

    def save_run() -> None:
        (out / "run.json").write_text(json.dumps(run, indent=2) + "\n")

    save_run()
    try:
        wanted = set(ids)
        shot_ids = {i for v in manifest["few_shot"].values() for i in v}
        records, shots = {}, {}
        for path in record_files.values():
            for r in read_records(path):
                if r.id in wanted:
                    records[r.id] = r
                elif r.id in shot_ids:
                    shots[r.id] = r
        missing = wanted - records.keys()
        if missing:
            raise RuntimeError(f"{len(missing)} eval ids not found, e.g. {sorted(missing)[:3]}")
        ordered = [records[i] for i in ids]
        few_shot = (
            {task: [shots[i] for i in rids] for task, rids in manifest["few_shot"].items()}
            if args.mode == "few"
            else None
        )
        run["few_shot_ids"] = manifest["few_shot"] if few_shot else None

        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams
        from vllm.inputs import TokensPrompt
        from vllm.lora.request import LoRARequest

        tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
        prompts = build_prompts(tok, ordered, few_shot)
        dec = cfg["decoding"]
        max_prompt = dec["max_model_len"] - dec["max_tokens"]

        t_load = time.time()
        lora_kwargs = {"enable_lora": True, "max_lora_rank": MAX_LORA_RANK} if args.adapter else {}
        llm = LLM(
            model=MODEL,
            revision=REVISION,
            tokenizer_revision=REVISION,
            dtype="float16",
            max_model_len=dec["max_model_len"],
            gpu_memory_utilization=args.gpu_memory_utilization,
            seed=0,
            **lora_kwargs,
        )
        run["load_seconds"] = round(time.time() - t_load, 1)
        run["gpu_mem_used_mib_after_load"] = gpu_mem_used_mib()  # includes vLLM's preallocated KV cache
        params = SamplingParams(temperature=dec["temperature"], max_tokens=dec["max_tokens"], seed=0)
        lora = LoRARequest("adapter", 1, args.adapter) if args.adapter else None

        timing: dict[str, float] = {}

        def generate(batch: list[list[int]]) -> list[Generation]:
            t0 = time.time()
            outs = llm.generate([TokensPrompt(prompt_token_ids=p) for p in batch], params, lora_request=lora)
            timing["generate_seconds"] = round(time.time() - t0, 1)
            gens = []
            for o in outs:
                c = o.outputs[0]
                m = getattr(o, "metrics", None)
                ttft = getattr(m, "first_token_latency", None) if m else None
                gens.append(
                    Generation(c.text, c.finish_reason, len(c.token_ids), None, round(ttft, 4) if ttft else None)
                )
            return gens

        rows = run_eval(ordered, prompts, generate, max_prompt_tokens=max_prompt, run_id=run_id, mode=args.mode)
        write_jsonl(str(out / "predictions.jsonl"), rows)
        agg = metrics.aggregate(rows)
        (out / "metrics.json").write_text(json.dumps(agg, indent=2) + "\n")
        flat = metrics.flat_rows(agg)
        with open(out / "metrics.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["run_id", "slice", "metric", "value", "num", "den"])
            w.writeheader()
            for row in flat:
                w.writerow({"run_id": run_id, **row})

        gen_tokens = sum(r.get("output_tokens") or 0 for r in rows)
        prompt_tokens = sum(r["prompt_tokens"] for r in rows if r["outcome"] != "skipped")
        run.update(
            {
                "status": "complete",
                **timing,
                "tokens": {"prompt": prompt_tokens, "generated": gen_tokens},
                "throughput_generated_tok_s": round(gen_tokens / timing["generate_seconds"], 1),
                "ttft_note": "offline batch: first_token_latency includes queueing behind the whole batch",
                "headline": {k: v["pass_rate"] for k, v in agg["slices"].items() if k.startswith(("task:", "all"))},
            }
        )
    except Exception as e:  # noqa: BLE001 - recorded in run.json, then re-raised
        run.update({"status": "failed", "error": f"{type(e).__name__}: {e}"})
        save_run()
        raise
    finally:
        try:  # best effort: the device name must not mask the run's own error
            import torch

            run["device"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        except Exception as e:  # noqa: BLE001
            run["device"] = f"unknown ({type(e).__name__}: {e})"
        run["versions"] = package_versions(PACKAGES)
        run["finished_utc"] = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        save_run()
    print(json.dumps({"run_id": run_id, "status": run["status"], "headline": run.get("headline")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
