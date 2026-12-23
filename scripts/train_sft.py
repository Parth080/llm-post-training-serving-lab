"""Supervised fine-tuning of Qwen3-1.7B with LoRA, with checkpoints that survive the session ending.

The config decides precision: the main runs (configs/sft.toml, sft_large.toml, sft_rank8.toml) train a
bf16 LoRA on the unquantised base on an L4; configs/sft_smoke.toml trains a 4-bit NF4 QLoRA in fp16,
because a T4 has no native bf16. The loss covers only the reply tokens; over-long examples are
dropped (counted in the run record), never truncated.

    python scripts/train_sft.py --config CONFIG --run-name NAME --out-dir DIR
        [--records-dir DIR]      # default artifacts/data/data-v1/records (from scripts/prepare_data.py)
        [--stop-after-steps N]   # simulate an interruption: save (and publish), then exit
        [--fresh-local]          # delete local checkpoints first, forcing a resume from the HF repo
        [--no-hub]               # local checkpoints only: no uploads, LLM_LAB_HF_REPO not needed

Writes <out-dir>/<run-name>/: run-<UTC>.json (one per invocation), batch_inspection.txt, train_log.jsonl.
Checkpoints and the final adapter go to $LLM_LAB_CKPT_DIR/<run-name>/ (default /tmp/llm-lab/ckpt).
Unless --no-hub, checkpoints are published to checkpoints/<run-name>/ and the final adapter to
adapters/<run-name>/ in the HF model repo named by LLM_LAB_HF_REPO, and an interrupted run resumes from there.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
import tomllib
from pathlib import Path
from typing import Any

# _common (in this folder) also puts src/ on sys.path for the llm_lab imports.
from _common import (
    DEFAULT_RECORDS_DIR,
    KEEP_CHECKPOINTS,
    NATIVE_BF16_CAPABILITY,
    ROOT,
    checkpoint_dir,
    data_summary,
    git_sha,
    package_versions,
    read_id_list,
    records_file,
    sft_training_records,
    truncate_jsonl,
)
from llm_lab import sft_data
from llm_lab.publish import assert_no_credentials
from llm_lab.records import read_records
from llm_lab.settings import optional as optional_setting
from llm_lab.train_common import (
    COMPLETE,
    IDENTITY,
    identity,
    latest_complete_local,
    latest_complete_on_hub,
    same_run,
    sample_mixture,
)

PACKAGES = ("torch", "transformers", "peft", "bitsandbytes", "accelerate", "trl")
N_INSPECTED = 3  # examples written to batch_inspection.txt
PROMPT_TAIL_CHARS = 400  # how much of each masked prompt to show there


def prune_hub_checkpoints(api: Any, repo: str, run_name: str, keep: int) -> list[str]:
    """Delete all but the newest `keep` complete checkpoints of this run on HF (only under its own folder)."""
    prefix = f"checkpoints/{run_name}/"
    files = [f for f in api.list_repo_files(repo) if f.startswith(prefix)]
    complete = sorted({int(f.split("/")[2].split("-")[1]) for f in files if f.endswith(f"/{COMPLETE}")})
    doomed = [f"{prefix}checkpoint-{s}" for s in complete[:-keep]] if len(complete) > keep else []
    for folder in doomed:
        api.delete_folder(path_in_repo=folder, repo_id=repo, commit_message=f"{run_name}: prune {folder}")
    return doomed


def inspect_batch(tok: Any, examples: list[sft_data.TokenizedExample], path: Path) -> dict[str, bool]:
    """Human-readable view of a few prepared examples: masked prompt vs supervised reply."""
    lines, checks = [], {"labels_only_on_reply": True, "ends_with_im_end": True}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    for ex in examples[:N_INSPECTED]:
        first = next(i for i, t in enumerate(ex.labels) if t != sft_data.IGNORE)
        labeled = [t for t in ex.labels if t != sft_data.IGNORE]
        checks["labels_only_on_reply"] &= all(t != sft_data.IGNORE for t in ex.labels[first:])
        checks["ends_with_im_end"] &= labeled[-1] == im_end
        lines += [
            f"=== {ex.id}  ({ex.n_prompt} prompt tokens masked, {ex.n_completion} supervised)",
            "--- PROMPT (masked) tail:",
            tok.decode(ex.input_ids[:first])[-PROMPT_TAIL_CHARS:],
            "--- SUPERVISED:",
            tok.decode(labeled),
            "",
        ]
    path.write_text("\n".join(lines))
    return checks


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="SFT config, e.g. configs/sft.toml")
    ap.add_argument("--run-name", required=True, help="run id: names the output, checkpoint and HF folders")
    ap.add_argument("--out-dir", required=True, help="run records go to <out-dir>/<run-name>/")
    ap.add_argument("--records-dir", default=str(DEFAULT_RECORDS_DIR), help="records from scripts/prepare_data.py")
    ap.add_argument(
        "--stop-after-steps", type=int, default=None, help="save (and publish) at step N, then exit (resume test)"
    )
    ap.add_argument(
        "--fresh-local", action="store_true", help="delete local checkpoints first, forcing a resume from the HF repo"
    )
    ap.add_argument("--no-hub", action="store_true", help="keep checkpoints local: no uploads, no LLM_LAB_HF_REPO")
    args = ap.parse_args()

    # Settle where checkpoints go before writing anything, so a missing setting fails fast.
    api, hf_repo = None, None
    if not args.no_hub:
        hf_repo = optional_setting("LLM_LAB_HF_REPO")
        if not hf_repo:
            raise SystemExit(
                "LLM_LAB_HF_REPO is not set: it names the HF model repo that checkpoints and the adapter are "
                "published to. Set it in .env (see .env.example), or pass --no-hub to keep checkpoints local."
            )
        from huggingface_hub import HfApi

        api = HfApi()

    cfg = tomllib.loads(Path(args.config).read_text())
    summary = data_summary(cfg["data_version"])
    # Optional: train ids reserved for later stages (the DPO/GRPO prompts) are never trained on here.
    # The id list's digest joins the identity, so a changed list never resumes an old checkpoint.
    ident_cfg = cfg
    if cfg.get("exclude_ids_file"):
        ex_path = ROOT / cfg["exclude_ids_file"]
        read_id_list(ex_path)  # fails with a clear message if the file is missing
        ident_cfg = {**cfg, "exclude_ids_sha256": hashlib.sha256(ex_path.read_bytes()).hexdigest()}
    ident = identity(ident_cfg, summary, git_sha())
    train_path, val_path = records_file(args.records_dir, "train"), records_file(args.records_dir, "validation")
    out = Path(args.out_dir) / args.run_name
    out.mkdir(parents=True, exist_ok=True)
    ckpt_dir = checkpoint_dir(args.run_name)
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
        "versions": package_versions(PACKAGES),
    }

    def save_run() -> None:
        run_path.write_text(json.dumps(run, indent=2, default=str) + "\n")

    save_run()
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
        bf16_native = torch.cuda.get_device_capability(0) >= NATIVE_BF16_CAPABILITY
        if dtype is torch.bfloat16 and not bf16_native:
            # torch.cuda.is_bf16_supported() is True on a T4 via emulation; refuse instead of silently crawling.
            raise RuntimeError("config asks for bfloat16 but this GPU has no native bf16 (use float16)")
        run["precision"] = {
            "compute": dtype_name,
            "bf16_native": bf16_native,
            "quantization": cfg["model"]["quantization"],
        }

        # ---- data
        records = list(read_records(train_path)) + list(read_records(val_path))
        train_recs, train_counts = sft_training_records(cfg, records)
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
            def __init__(self, items: list[sft_data.TokenizedExample]) -> None:
                self.items = items

            def __len__(self) -> int:
                return len(self.items)

            def __getitem__(self, i: int) -> dict[str, Any]:
                e = self.items[i]
                # "length" feeds group_by_length sampling (similar lengths per batch, less padding).
                return {"input_ids": e.input_ids, "labels": e.labels, "length": len(e.input_ids)}

        def collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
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
            # The pinned transformers (5.25.1) has no `warmup_ratio`; a float in [0, 1) for `warmup_steps` is that ratio
            # of the total steps (TrainingArguments.get_warmup_steps), so the config keeps calling it a ratio.
            warmup_steps=t["warmup_ratio"],
            num_train_epochs=t["epochs"],
            logging_steps=t["logging_steps"],
            save_strategy="steps",
            save_steps=t["save_steps"],
            save_total_limit=KEEP_CHECKPOINTS,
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
                        repo_id=hf_repo,
                        folder_path=str(ck),
                        path_in_repo=remote,
                        commit_message=f"{args.run_name}: {ck.name}",
                    )
                    (ck / COMPLETE).write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
                    api.upload_file(
                        path_or_fileobj=str(ck / COMPLETE),
                        path_in_repo=f"{remote}/{COMPLETE}",
                        repo_id=hf_repo,
                        commit_message=f"{args.run_name}: {ck.name} complete",
                    )
                else:
                    (ck / COMPLETE).write_text("local")
                run.setdefault("published_checkpoints", []).append(state.global_step)
                if api:
                    pruned = prune_hub_checkpoints(api, hf_repo, args.run_name, keep=KEEP_CHECKPOINTS)
                    run.setdefault("pruned_checkpoints", []).extend(pruned)
                save_run()

        # ---- resume
        resume = latest_complete_local(ckpt_dir)
        if resume is None and api:
            remote = latest_complete_on_hub(api.list_repo_files(hf_repo), args.run_name)
            if remote:
                from huggingface_hub import snapshot_download

                snap = Path(
                    snapshot_download(hf_repo, allow_patterns=[f"{remote}/*"], cache_dir="/tmp/llm-lab/hf-cache")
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
                # Log rows written after this checkpoint are produced again by the resumed run.
                "dropped_log_rows": truncate_jsonl(log_file, lambda row: row["step"] <= saved["step"]),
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
                    repo_id=hf_repo,
                    folder_path=str(adapter),
                    path_in_repo=f"adapters/{args.run_name}",
                    commit_message=f"{args.run_name}: final adapter",
                )
                api.upload_file(
                    path_or_fileobj=str(run_path),
                    path_in_repo=f"adapters/{args.run_name}/{COMPLETE}",
                    repo_id=hf_repo,
                    commit_message=f"{args.run_name}: adapter complete",
                )
            run["adapter"] = {"local": str(adapter), "hub": f"{hf_repo}/adapters/{args.run_name}" if api else None}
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
