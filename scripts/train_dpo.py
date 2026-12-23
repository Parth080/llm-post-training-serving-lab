"""DPO from an SFT LoRA adapter (TRL), with the same checkpoint identity and resume rules as SFT.

    python scripts/train_dpo.py --config CONFIG --run-name NAME --sft-adapter DIR --pairs FILE --out-dir DIR
        [--records-dir DIR]      # default artifacts/data/data-v1/records (from scripts/prepare_data.py)
        [--stop-after-steps N]   # save at step N, then exit (resume test)
        [--no-hub]               # accepted for symmetry with train_sft.py; this script never uploads

Configs: configs/dpo_v2.toml is the DPO recipe behind the published results (balanced pairs plus an SFT
term); configs/dpo.toml is the first recipe, kept because its over-refusal is documented;
configs/dpo_large.toml repeats dpo_v2 on the SFT-large adapter. Pairs come from scripts/sample_policy.py
and scripts/build_dpo_pairs.py.

Reference model: TRL copies the SFT adapter into a frozen "ref" adapter, so the policy
starts at SFT and the KL anchor is exactly SFT. Prompts are rendered with prompt/1 as in
SFT; TRL appends <|im_end|> to each reply, matching the SFT targets token for token.
Pairs that would not fit `max_length` were already dropped by build_dpo_pairs.py, and
this script refuses any that still don't (never truncates).

Writes run-<UTC>.json and train_log.jsonl to <out-dir>/<run-name>/, and checkpoints plus the final
adapter to $LLM_LAB_CKPT_DIR/<run-name>/ (default /tmp/llm-lab/ckpt). Nothing is uploaded: on Modal,
scripts/modal_app.py publishes the outputs from the laptop afterwards.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
import tomllib
from collections import Counter
from pathlib import Path

# _common (in this folder) also puts src/ on sys.path for the llm_lab imports.
from _common import (
    DEFAULT_RECORDS_DIR,
    KEEP_CHECKPOINTS,
    NATIVE_BF16_CAPABILITY,
    ROOT,
    checkpoint_dir,
    data_summary,
    git_sha,
    identity_config,
    package_versions,
    records_file,
    require_file,
    truncate_jsonl,
)
from llm_lab.publish import assert_no_credentials
from llm_lab.records import read_records
from llm_lab.sft_data import render_prompt
from llm_lab.train_common import COMPLETE, IDENTITY, identity, latest_complete_local, same_run

PACKAGES = ("torch", "transformers", "peft", "trl")


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="DPO config, e.g. configs/dpo_v2.toml")
    ap.add_argument("--run-name", required=True, help="run id: names the output and checkpoint folders")
    ap.add_argument("--sft-adapter", required=True, help="SFT LoRA adapter directory the policy starts from")
    ap.add_argument("--pairs", required=True, help="pairs.jsonl written by scripts/build_dpo_pairs.py")
    ap.add_argument("--out-dir", required=True, help="run records go to <out-dir>/<run-name>/")
    ap.add_argument("--records-dir", default=str(DEFAULT_RECORDS_DIR), help="records from scripts/prepare_data.py")
    ap.add_argument("--stop-after-steps", type=int, default=None, help="save at step N, then exit (resume test)")
    ap.add_argument("--no-hub", action="store_true", help="no effect: DPO checkpoints are always local only")
    args = ap.parse_args()

    cfg = tomllib.loads(Path(args.config).read_text())
    sft = tomllib.loads((ROOT / cfg["sft_config"]).read_text())
    summary = data_summary(sft["data_version"])
    adapter = Path(args.sft_adapter)
    adapter_weights = require_file(adapter / "adapter_model.safetensors", "--sft-adapter must be a LoRA adapter dir")
    pairs_path = require_file(args.pairs, "build it with scripts/build_dpo_pairs.py")
    train_path = records_file(args.records_dir, "train")
    # Identity covers the config, the exact pair file and the parent adapter weights.
    ident_cfg = {
        "dpo": identity_config(cfg),
        "pairs_sha256": sha256_file(pairs_path),
        "parent_adapter_sha256": sha256_file(adapter_weights),
    }
    ident = identity(ident_cfg, summary, git_sha())
    out = Path(args.out_dir) / args.run_name
    out.mkdir(parents=True, exist_ok=True)
    ckpt_dir = checkpoint_dir(args.run_name)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    run_path = out / f"run-{stamp}.json"
    run: dict = {
        "run_name": args.run_name,
        "stage": "dpo",
        "status": "running",
        "started_utc": stamp,
        "config": cfg,
        "identity": ident,
        "parent_checkpoint": str(adapter),
        "command": sys.argv,
        "reference_method": "TRL 'ref' adapter: frozen copy of the SFT LoRA adapter (policy starts at SFT)",
        "versions": package_versions(PACKAGES),
    }

    def save_run() -> None:
        run_path.write_text(json.dumps(run, indent=2, default=str) + "\n")

    save_run()
    try:
        import torch
        from datasets import Dataset
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback, set_seed
        from trl import DPOConfig, DPOTrainer

        set_seed(cfg["seed"])
        if torch.cuda.get_device_capability(0) < NATIVE_BF16_CAPABILITY:
            raise RuntimeError("DPO config uses bf16; this GPU has no native bf16")
        run["device"] = torch.cuda.get_device_name(0)
        model_cfg = sft["model"]
        tok = AutoTokenizer.from_pretrained(model_cfg["id"], revision=model_cfg["revision"])
        records = {r.id: r for r in read_records(train_path)}
        with open(pairs_path, encoding="utf-8") as f:
            pairs = [json.loads(line) for line in f if line.strip()]
        rows = []
        for p in pairs:
            rec = records[p["record_id"]]
            if rec.split != "train":
                raise RuntimeError(f"pair {p['record_id']} is not from the train split")
            prompt = render_prompt(tok, rec)
            n_prompt = len(tok(prompt, add_special_tokens=False)["input_ids"])
            longest = max(len(tok(t, add_special_tokens=False)["input_ids"]) for t in (p["chosen"], p["rejected"]))
            if n_prompt + longest + 1 > cfg["pairs"]["max_length"]:
                raise RuntimeError(f"pair for {p['record_id']} exceeds max_length; rebuild pairs")
            rows.append({"prompt": prompt, "chosen": p["chosen"], "rejected": p["rejected"]})
        if cfg["pairs"].get("balance_abstain_direction"):
            from llm_lab.dpo_pairs import Pair, assert_direction_balanced

            assert_direction_balanced([Pair(**p) for p in pairs])  # refuse to train on an imbalanced set
        run["data"] = {
            "pairs": len(rows),
            "pairs_sha256": ident_cfg["pairs_sha256"],
            "by_category": dict(Counter(p["rejected_category"] for p in pairs)),
        }

        base = AutoModelForCausalLM.from_pretrained(
            model_cfg["id"], revision=model_cfg["revision"], dtype=torch.bfloat16, device_map={"": 0}
        )
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base.enable_input_require_grads()
        model = PeftModel.from_pretrained(base, str(adapter), is_trainable=True)
        trainable, total = model.get_nb_trainable_parameters()
        run["lora"] = {"trainable_params": trainable, "total_params": total, "start": "SFT adapter, trainable"}
        t = cfg["train"]
        dargs = DPOConfig(
            output_dir=str(ckpt_dir),
            beta=t["beta"],
            loss_type=t["loss_type"] if isinstance(t["loss_type"], list) else [t["loss_type"]],
            loss_weights=t.get("loss_weights"),
            max_length=cfg["pairs"]["max_length"],
            learning_rate=t["learning_rate"],
            lr_scheduler_type=t["lr_scheduler"],
            # The pinned transformers (5.25.1) has no `warmup_ratio`; a float in [0, 1) for `warmup_steps` is that ratio
            # of the total steps (TrainingArguments.get_warmup_steps, inherited by DPOConfig).
            warmup_steps=t["warmup_ratio"],
            num_train_epochs=t["epochs"],
            per_device_train_batch_size=t["per_device_batch_size"],
            gradient_accumulation_steps=t["gradient_accumulation_steps"],
            logging_steps=t["logging_steps"],
            save_strategy="steps",
            save_steps=t["save_steps"],
            save_total_limit=KEEP_CHECKPOINTS,
            bf16=True,
            report_to=[],
            seed=cfg["seed"],
            data_seed=cfg["seed"],
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            remove_unused_columns=False,
        )
        log_file = out / "train_log.jsonl"

        class Publish(TrainerCallback):
            def on_train_begin(self, a, state, control, **kw):
                sched = kw.get("lr_scheduler")
                run["train_begin"] = {
                    "global_step": state.global_step,
                    "max_steps": state.max_steps,
                    "scheduler_last_epoch": getattr(sched, "last_epoch", None),
                }
                save_run()

            def on_log(self, a, state, control, logs=None, **kw):
                with open(log_file, "a") as f:
                    f.write(
                        json.dumps(
                            {
                                "step": state.global_step,
                                **(logs or {}),
                                "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                            }
                        )
                        + "\n"
                    )

            def on_step_end(self, a, state, control, **kw):
                if args.stop_after_steps and state.global_step >= args.stop_after_steps:
                    control.should_save = True
                    control.should_training_stop = True

            def on_save(self, a, state, control, **kw):
                ck = ckpt_dir / f"checkpoint-{state.global_step}"
                (ck / IDENTITY).write_text(json.dumps({**ident, "step": state.global_step}, indent=2))
                (ck / COMPLETE).write_text("local")
                run.setdefault("published_checkpoints", []).append(state.global_step)
                save_run()

        resume = latest_complete_local(ckpt_dir)
        if resume is not None:
            saved = json.loads((resume / IDENTITY).read_text())
            if not same_run(saved, ident):
                raise RuntimeError(f"refusing to resume {resume.name}: config, pairs or parent adapter differ")
            run["resumed_from"] = {
                "checkpoint": resume.name,
                "step": saved["step"],
                "saved_git_sha": saved["git_sha"],
                # Log rows written after this checkpoint are produced again by the resumed run.
                "dropped_log_rows": truncate_jsonl(log_file, lambda row: row["step"] <= saved["step"]),
            }
            save_run()

        trainer = DPOTrainer(
            model=model,
            ref_model=None,
            args=dargs,
            train_dataset=Dataset.from_list(rows),
            processing_class=tok,
            callbacks=[Publish()],
        )
        t0 = time.time()
        result = trainer.train(resume_from_checkpoint=str(resume) if resume else None)
        run.update(
            {
                "train_seconds": round(time.time() - t0, 1),
                "global_step": trainer.state.global_step,
                "train_metrics": result.metrics,
                "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            }
        )
        finished = trainer.state.global_step >= trainer.state.max_steps
        if finished:
            final = ckpt_dir / "final-adapter"
            if final.exists():
                shutil.rmtree(final)
            trainer.model.save_pretrained(final, selected_adapters=["default"])
            tok.save_pretrained(final)
            # PEFT nests a non-default adapter under its name; keep the policy adapter at the top level.
            nested = final / "default"
            if nested.exists():
                for item in nested.iterdir():
                    shutil.move(str(item), final / item.name)
                nested.rmdir()
            assert_no_credentials(final)
            run["adapter"] = {"local": str(final)}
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
                for k in ("run_name", "status", "global_step", "resumed_from", "peak_vram_gib", "train_seconds")
            },
            default=str,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
