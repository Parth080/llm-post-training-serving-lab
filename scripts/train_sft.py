"""SFT with QLoRA on a T4, with checkpoints that survive the session ending.

    python scripts/train_sft.py --config configs/sft_smoke.toml --run-name NAME --out-dir runs/
        [--stop-after-steps N]   # simulate an interruption: save, publish, exit
        [--fresh-local]          # delete local checkpoints first, forcing a resume from the HF repo
        [--no-hub]               # local only (no uploads)

Writes <out-dir>/<run-name>/: run-*.json, batch_inspection.txt, train_log.jsonl. The final adapter
goes to $LLM_LAB_CKPT_DIR/<run-name>/final-adapter (default /tmp/llm-lab/ckpt).
Publishes checkpoints to HF checkpoints/<run-name>/ and the final adapter to adapters/<run-name>/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import tomllib
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_lab import sft_data  # noqa: E402
from llm_lab.publish import assert_no_credentials  # noqa: E402
from llm_lab.records import read_records  # noqa: E402
from llm_lab.train_common import (  # noqa: E402
    COMPLETE,
    IDENTITY,
    identity,
    latest_complete_local,
    latest_complete_on_hub,
    same_run,
    sample_mixture,
)

HF_REPO = ""  # set from LLM_LAB_HF_REPO only when publishing to the hub


def versions() -> dict:
    out = {"python": platform.python_version()}
    for n in ("torch", "transformers", "peft", "bitsandbytes", "accelerate", "trl"):
        try:
            out[n] = metadata.version(n)
        except metadata.PackageNotFoundError:
            out[n] = None
    return out


def git_sha() -> str | None:
    try:
        return subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        f = ROOT / "GIT_SHA"
        return f.read_text().strip() if f.exists() else None


def prune_hub_checkpoints(api, run_name: str, keep: int) -> list[str]:
    """Delete all but the newest `keep` complete checkpoints of this run on HF (only under its own folder)."""
    prefix = f"checkpoints/{run_name}/"
    files = [f for f in api.list_repo_files(HF_REPO) if f.startswith(prefix)]
    complete = sorted({int(f.split("/")[2].split("-")[1]) for f in files if f.endswith(f"/{COMPLETE}")})
    doomed = [f"{prefix}checkpoint-{s}" for s in complete[:-keep]] if len(complete) > keep else []
    for folder in doomed:
        api.delete_folder(path_in_repo=folder, repo_id=HF_REPO, commit_message=f"{run_name}: prune {folder}")
    return doomed


def inspect_batch(tok, examples: list[sft_data.TokenizedExample], path: Path) -> dict:
    """Human-readable view of a few prepared examples: masked prompt vs supervised reply."""
    lines, checks = [], {"labels_only_on_reply": True, "ends_with_im_end": True}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    for ex in examples[:3]:
        first = next(i for i, t in enumerate(ex.labels) if t != sft_data.IGNORE)
        labeled = [t for t in ex.labels if t != sft_data.IGNORE]
        checks["labels_only_on_reply"] &= all(t != sft_data.IGNORE for t in ex.labels[first:])
        checks["ends_with_im_end"] &= labeled[-1] == im_end
        lines += [
            f"=== {ex.id}  ({ex.n_prompt} prompt tokens masked, {ex.n_completion} supervised)",
            "--- PROMPT (masked) tail:",
            tok.decode(ex.input_ids[:first])[-400:],
            "--- SUPERVISED:",
            tok.decode(labeled),
            "",
        ]
    path.write_text("\n".join(lines))
    return checks


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--records-dir", default=str(ROOT / "artifacts" / "data" / "data-v1" / "records"))
    ap.add_argument("--stop-after-steps", type=int, default=None)
    ap.add_argument("--fresh-local", action="store_true")
    ap.add_argument("--no-hub", action="store_true")
    args = ap.parse_args()

    cfg = tomllib.loads(Path(args.config).read_text())
    summary = json.loads((ROOT / "data" / "manifests" / cfg["data_version"] / "summary.json").read_text())
    # Optional: train ids reserved for later stages (e.g. DPO/GRPO prompts) are never used here.
    exclude: set[str] = set()
    ident_cfg = cfg
    if cfg.get("exclude_ids_file"):
        ex_path = ROOT / cfg["exclude_ids_file"]
        exclude = {x.strip() for x in ex_path.read_text().splitlines() if x.strip() and not x.startswith("#")}
        ident_cfg = {**cfg, "exclude_ids_sha256": hashlib.sha256(ex_path.read_bytes()).hexdigest()}
    ident = identity(ident_cfg, summary, git_sha())
    out = Path(args.out_dir) / args.run_name
    out.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(os.environ.get("LLM_LAB_CKPT_DIR", "/tmp/llm-lab/ckpt")) / args.run_name
    if args.fresh_local and ckpt_dir.exists():
        shutil.rmtree(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    invocation = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    run_path = out / f"run-{invocation}.json"
    run: dict = {
        "run_name": args.run_name,
        "stage": "sft",
        "status": "running",
        "started_utc": invocation,
        "config_file": Path(args.config).name,
        "config": cfg,
        "identity": ident,
        "command": sys.argv,
        "parent_checkpoint": None,
        "model": cfg["model"],
        "versions": versions(),
    }

    def save_run() -> None:
        run_path.write_text(json.dumps(run, indent=2, default=str) + "\n")

    save_run()
    api = None
    if not args.no_hub:
        global HF_REPO
        from huggingface_hub import HfApi

        from llm_lab.local_settings import get as setting

        HF_REPO = setting("LLM_LAB_HF_REPO")

        api = HfApi()

    try:
        import torch
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
            Trainer,
            TrainerCallback,
            TrainingArguments,
            set_seed,
        )

        set_seed(cfg["seed"])
        run["device"] = torch.cuda.get_device_name(0)
        dtype_name = cfg["model"].get("dtype", "float16")
        dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16}[dtype_name]
        bf16_native = torch.cuda.get_device_capability(0) >= (8, 0)
        if dtype is torch.bfloat16 and not bf16_native:
            # torch.cuda.is_bf16_supported() is True on a T4 via emulation; refuse instead of silently crawling.
            raise RuntimeError("config asks for bfloat16 but this GPU has no native bf16 (use float16)")
        run["precision"] = {
            "compute": dtype_name,
            "bf16_native": bf16_native,
            "quantization": cfg["model"]["quantization"],
        }

        # ---- data
        records = list(read_records(Path(args.records_dir) / "train.jsonl")) + list(
            read_records(Path(args.records_dir) / "validation.jsonl")
        )
        train_pool = [r for r in records if r.id not in exclude]
        train_recs, train_counts = sample_mixture(train_pool, cfg["mixture"], cfg["seed"], "train")
        if exclude and any(r.id in exclude for r in train_recs):
            raise RuntimeError("an excluded id reached the training mixture")
        val_recs, val_counts = sample_mixture(records, cfg["validation_mixture"], cfg["seed"], "validation")
        tok = AutoTokenizer.from_pretrained(cfg["model"]["id"], revision=cfg["model"]["revision"])
        train_ex, train_stats = sft_data.build(tok, train_recs, cfg["max_length"])
        val_ex, val_stats = sft_data.build(tok, val_recs, cfg["max_length"])
        run["data"] = {
            "train_mixture": train_counts,
            "validation_mixture": val_counts,
            "train": train_stats.to_dict(),
            "validation": val_stats.to_dict(),
            "train_tokens": sum(len(e.input_ids) for e in train_ex),
            "train_supervised_tokens": sum(e.n_completion for e in train_ex),
        }
        run["batch_inspection"] = inspect_batch(tok, train_ex, out / "batch_inspection.txt")
        if not all(run["batch_inspection"].values()):
            raise RuntimeError(f"label check failed: {run['batch_inspection']}")
        save_run()

        class ListDataset(torch.utils.data.Dataset):
            def __init__(self, items):
                self.items = items

            def __len__(self):
                return len(self.items)

            def __getitem__(self, i):
                e = self.items[i]
                return {"input_ids": e.input_ids, "labels": e.labels, "length": len(e.input_ids)}

        def collate(batch):
            exs = [sft_data.TokenizedExample("", b["input_ids"], b["labels"]) for b in batch]
            return {k: torch.tensor(v) for k, v in sft_data.collate(exs, tok.pad_token_id).items()}

        # ---- model
        quant = None
        if cfg["model"]["quantization"] == "4bit-nf4":
            quant = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype,
            )
        elif cfg["model"]["quantization"] != "none":
            raise ValueError(f"unknown quantization {cfg['model']['quantization']!r}")
        model = AutoModelForCausalLM.from_pretrained(
            cfg["model"]["id"],
            revision=cfg["model"]["revision"],
            dtype=dtype,
            quantization_config=quant,
            device_map={"": 0},
        )
        if quant is not None:
            model = prepare_model_for_kbit_training(
                model, use_gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        else:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.enable_input_require_grads()
        lcfg = cfg["lora"]
        model = get_peft_model(
            model,
            LoraConfig(
                r=lcfg["r"],
                lora_alpha=lcfg["alpha"],
                lora_dropout=lcfg["dropout"],
                target_modules=lcfg["target_modules"],
                task_type="CAUSAL_LM",
            ),
        )
        trainable, total = model.get_nb_trainable_parameters()
        resolved = sorted(
            {n.split(".lora_A")[0].rsplit(".", 1)[-1] for n, _ in model.named_modules() if ".lora_A" in n}
        )
        run["lora"] = {
            "trainable_params": trainable,
            "total_params": total,
            "resolved_target_modules": resolved,
            "n_adapted_layers": sum(1 for n, _ in model.named_modules() if n.endswith("lora_A")),
        }
        save_run()

        t = cfg["train"]
        targs = TrainingArguments(
            output_dir=str(ckpt_dir),
            per_device_train_batch_size=t["per_device_batch_size"],
            per_device_eval_batch_size=t["per_device_batch_size"],
            gradient_accumulation_steps=t["gradient_accumulation_steps"],
            learning_rate=t["learning_rate"],
            lr_scheduler_type=t["lr_scheduler"],
            warmup_steps=t["warmup_ratio"],
            num_train_epochs=t["epochs"],
            logging_steps=t["logging_steps"],
            save_strategy="steps",
            save_steps=t["save_steps"],
            save_total_limit=2,
            eval_strategy="steps",
            eval_steps=t["eval_steps"],
            fp16=dtype is torch.float16,
            bf16=dtype is torch.bfloat16,
            report_to=[],
            seed=cfg["seed"],
            data_seed=cfg["seed"],
            train_sampling_strategy="group_by_length",
            length_column_name="length",
            remove_unused_columns=False,
            dataloader_num_workers=0,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
        run["effective_batch_size"] = t["per_device_batch_size"] * t["gradient_accumulation_steps"]
        log_file = out / "train_log.jsonl"

        class Publish(TrainerCallback):
            """identity.json, upload to HF, then the COMPLETE marker; optional simulated interruption."""

            def on_train_begin(self, a, state, control, **kw):
                sched = kw.get("lr_scheduler")
                run["train_begin"] = {
                    "global_step": state.global_step,
                    "max_steps": state.max_steps,
                    "scheduler_last_epoch": getattr(sched, "last_epoch", None),
                }
                save_run()

            def on_log(self, a, state, control, logs=None, **kw):
                rec = {
                    "step": state.global_step,
                    **(logs or {}),
                    "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                }
                with open(log_file, "a") as f:
                    f.write(json.dumps(rec) + "\n")

            def on_step_end(self, a, state, control, **kw):
                if args.stop_after_steps and state.global_step >= args.stop_after_steps:
                    control.should_save = True
                    control.should_training_stop = True

            def on_save(self, a, state, control, **kw):
                ck = ckpt_dir / f"checkpoint-{state.global_step}"
                (ck / IDENTITY).write_text(json.dumps({**ident, "step": state.global_step}, indent=2))
                if api:
                    assert_no_credentials(ck)
                    remote = f"checkpoints/{args.run_name}/{ck.name}"
                    api.upload_folder(
                        repo_id=HF_REPO,
                        folder_path=str(ck),
                        path_in_repo=remote,
                        commit_message=f"{args.run_name}: {ck.name}",
                    )
                    (ck / COMPLETE).write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
                    api.upload_file(
                        path_or_fileobj=str(ck / COMPLETE),
                        path_in_repo=f"{remote}/{COMPLETE}",
                        repo_id=HF_REPO,
                        commit_message=f"{args.run_name}: {ck.name} complete",
                    )
                else:
                    (ck / COMPLETE).write_text("local")
                run.setdefault("published_checkpoints", []).append(state.global_step)
                if api:
                    run.setdefault("pruned_checkpoints", []).extend(prune_hub_checkpoints(api, args.run_name, keep=2))
                save_run()

        # ---- resume
        resume = latest_complete_local(ckpt_dir)
        if resume is None and api:
            remote = latest_complete_on_hub(api.list_repo_files(HF_REPO), args.run_name)
            if remote:
                from huggingface_hub import snapshot_download

                snap = Path(
                    snapshot_download(HF_REPO, allow_patterns=[f"{remote}/*"], cache_dir="/tmp/llm-lab/hf-cache")
                )
                resume = ckpt_dir / Path(remote).name
                shutil.copytree(snap / remote, resume, dirs_exist_ok=True)
                run["resume_source"] = "hf_hub"
        if resume is not None:
            saved = json.loads((resume / IDENTITY).read_text())
            if not same_run(saved, ident):
                raise RuntimeError(f"refusing to resume {resume.name}: config/data identity differs")
            run["resumed_from"] = {
                "checkpoint": resume.name,
                "step": saved["step"],
                "source": run.get("resume_source", "local"),
                "saved_git_sha": saved["git_sha"],
            }
            save_run()

        trainer = Trainer(
            model=model,
            args=targs,
            train_dataset=ListDataset(train_ex),
            eval_dataset=ListDataset(val_ex),
            data_collator=collate,
            callbacks=[Publish()],
        )
        t0 = time.time()
        result = trainer.train(resume_from_checkpoint=str(resume) if resume else None)
        run["train_seconds"] = round(time.time() - t0, 1)
        run["global_step"] = trainer.state.global_step
        run["train_metrics"] = result.metrics
        run["peak_vram_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        run["scheduler_last_epoch_end"] = getattr(trainer.lr_scheduler, "last_epoch", None)

        finished = trainer.state.global_step >= trainer.state.max_steps
        if finished:
            run["final_eval"] = trainer.evaluate()
            adapter = ckpt_dir / "final-adapter"  # outside runs/: weights go to adapters/ on HF, not runs/
            model.save_pretrained(adapter)
            tok.save_pretrained(adapter)
            if api:
                assert_no_credentials(adapter)
                api.upload_folder(
                    repo_id=HF_REPO,
                    folder_path=str(adapter),
                    path_in_repo=f"adapters/{args.run_name}",
                    commit_message=f"{args.run_name}: final adapter",
                )
                api.upload_file(
                    path_or_fileobj=str(run_path),
                    path_in_repo=f"adapters/{args.run_name}/{COMPLETE}",
                    repo_id=HF_REPO,
                    commit_message=f"{args.run_name}: adapter complete",
                )
            run["adapter"] = {"local": str(adapter), "hub": f"{HF_REPO}/adapters/{args.run_name}" if api else None}
        run["status"] = "complete" if finished else "interrupted"
    except Exception as e:  # noqa: BLE001
        run.update({"status": "failed", "error": f"{type(e).__name__}: {e}"})
        save_run()
        raise
    finally:
        run["finished_utc"] = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        save_run()
    print(
        json.dumps(
            {
                k: run.get(k)
                for k in (
                    "run_name",
                    "status",
                    "global_step",
                    "resumed_from",
                    "train_begin",
                    "peak_vram_gib",
                    "train_seconds",
                )
            },
            indent=2,
            default=str,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
