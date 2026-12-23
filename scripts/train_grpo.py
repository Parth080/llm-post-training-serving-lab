"""GRPO from an SFT LoRA adapter (TRL), rewarded by rewards/1, with SFT-style checkpoint identity and resume.

    python scripts/train_grpo.py --config CONFIG --run-name NAME --sft-adapter DIR --out-dir DIR
        [--records-dir DIR]      # default artifacts/data/data-v1/records (from scripts/prepare_data.py)
        [--stop-after-steps N]   # save at step N, then exit (resume test)
        [--max-steps N]          # override train.max_steps (smoke runs)
        [--no-hub]               # accepted for symmetry with train_sft.py; this script never uploads

Prompts: train-split items the `sft_config` run never trained on, either the ids in `prompt_ids_file`
(picked by scripts/select_grpo_prompts.py) or a `prompt_mixture` sample. They are also checked against
the training set of the adapter's own SFT run (`parent_sft_config`, default `sft_config`); any overlap
stops the run. Prompts longer than `max_prompt_tokens` are dropped (counted), never cut.

KL reference: TRL copies the SFT adapter into a frozen "ref" adapter, so the KL term
anchors to SFT. Every rollout's reward breakdown (format, correct, false_refusal,
hallucination, outcome) goes to rollouts.jsonl, and their means are logged per step.

Writes run-<UTC>.json, train_log.jsonl and rollouts.jsonl to <out-dir>/<run-name>/, and checkpoints plus
the final adapter to $LLM_LAB_CKPT_DIR/<run-name>/ (default /tmp/llm-lab/ckpt). Nothing is uploaded: on
Modal, scripts/modal_app.py publishes the outputs from the laptop afterwards.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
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
    assert_not_trained_on,
    checkpoint_dir,
    data_summary,
    git_sha,
    identity_config,
    package_versions,
    parent_sft_config,
    read_id_list,
    records_file,
    require_file,
    sft_training_records,
    truncate_jsonl,
)
from llm_lab.publish import assert_no_credentials
from llm_lab.records import read_records
from llm_lab.rewards import REWARDS_VERSION, W_CORRECT, W_FALSE_REFUSAL, W_FORMAT, W_HALLUCINATION, score
from llm_lab.sft_data import render_prompt
from llm_lab.train_common import COMPLETE, IDENTITY, identity, latest_complete_local, same_run, sample_mixture

PACKAGES = ("torch", "transformers", "peft", "trl")
COMPLETION_LOG_CHARS = 600  # completion text kept per rollout in rollouts.jsonl


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="GRPO config, e.g. configs/grpo_large_false_refusal.toml")
    ap.add_argument("--run-name", required=True, help="run id: names the output and checkpoint folders")
    ap.add_argument("--sft-adapter", required=True, help="SFT LoRA adapter directory the policy starts from")
    ap.add_argument("--out-dir", required=True, help="run records go to <out-dir>/<run-name>/")
    ap.add_argument("--records-dir", default=str(DEFAULT_RECORDS_DIR), help="records from scripts/prepare_data.py")
    ap.add_argument("--stop-after-steps", type=int, default=None, help="save at step N, then exit (resume test)")
    ap.add_argument("--max-steps", type=int, default=None, help="override train.max_steps (smoke runs)")
    ap.add_argument("--no-hub", action="store_true", help="no effect: GRPO checkpoints are always local only")
    args = ap.parse_args()

    cfg = tomllib.loads(Path(args.config).read_text())
    if args.max_steps:
        cfg["train"]["max_steps"] = args.max_steps
    sft = tomllib.loads((ROOT / cfg["sft_config"]).read_text())
    parent_config = parent_sft_config(cfg)
    parent = tomllib.loads((ROOT / parent_config).read_text())
    summary = data_summary(sft["data_version"])
    train_path = records_file(args.records_dir, "train")
    adapter = Path(args.sft_adapter)
    adapter_weights = require_file(adapter / "adapter_model.safetensors", "--sft-adapter must be a LoRA adapter dir")
    w_false_refusal = float(cfg.get("reward", {}).get("w_false_refusal", W_FALSE_REFUSAL))
    if not math.isfinite(w_false_refusal) or w_false_refusal < 0:
        ap.error("reward.w_false_refusal must be finite and nonnegative")
    reward_cfg = {
        "version": REWARDS_VERSION,
        "w_format": W_FORMAT,
        "w_correct": W_CORRECT,
        "w_false_refusal": w_false_refusal,
        "w_hallucination": W_HALLUCINATION,
    }
    ids_file = ROOT / cfg["prompt_ids_file"] if cfg.get("prompt_ids_file") else None
    wanted = read_id_list(ids_file) if ids_file else None
    ident_cfg = {
        "prompt_ids_sha256": hashlib.sha256(ids_file.read_bytes()).hexdigest() if ids_file else None,
        "grpo": identity_config(cfg),
        "rewards": reward_cfg,
        "parent_adapter_sha256": hashlib.sha256(adapter_weights.read_bytes()).hexdigest(),
    }
    ident = identity(ident_cfg, summary, git_sha())
    out = Path(args.out_dir) / args.run_name
    out.mkdir(parents=True, exist_ok=True)
    ckpt_dir = checkpoint_dir(args.run_name)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    run_path = out / f"run-{stamp}.json"
    t = cfg["train"]
    run: dict = {
        "run_name": args.run_name,
        "stage": "grpo",
        "status": "running",
        "started_utc": stamp,
        "config": cfg,
        "rewards": reward_cfg,
        "identity": ident,
        "parent_checkpoint": str(adapter),
        "command": sys.argv,
        "kl": {"beta": t["beta"], "reference": "frozen copy of the SFT LoRA adapter"},
        "group_size": t["num_generations"],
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
        from trl import GRPOConfig, GRPOTrainer

        set_seed(cfg["seed"])
        if torch.cuda.get_device_capability(0) < NATIVE_BF16_CAPABILITY:
            raise RuntimeError("GRPO config uses bf16; this GPU has no native bf16")
        run["device"] = torch.cuda.get_device_name(0)
        model_cfg = sft["model"]
        tok = AutoTokenizer.from_pretrained(model_cfg["id"], revision=model_cfg["revision"])
        train_recs = list(read_records(train_path))
        # Prompts come from train items the `sft_config` run never trained on.
        seen = {r.id for r in sft_training_records(sft, train_recs)[0]}
        fresh = [r for r in train_recs if r.id not in seen]
        if wanted is not None:
            # Prompts chosen where the SFT policy is unsure (mixed outcomes), from a pinned id list.
            chosen = [r for r in fresh if r.id in wanted]
            if len(chosen) != len(wanted):
                raise RuntimeError(f"{len(wanted) - len(chosen)} listed prompts are not fresh train items")
            counts = {"prompt_ids_file": cfg["prompt_ids_file"], "prompts": len(chosen)}
        else:
            chosen, counts = sample_mixture(fresh, cfg["prompt_mixture"], cfg["seed"], "train")
        records = {r.id: r for r in chosen}
        rows, too_long = [], 0
        for r in chosen:
            prompt = render_prompt(tok, r)
            if len(tok(prompt, add_special_tokens=False)["input_ids"]) > t["max_prompt_tokens"]:
                too_long += 1
                continue
            rows.append({"prompt": prompt, "record_id": r.id})
        # The adapter may come from another SFT run (e.g. SFT-large trains on far more items): none of the
        # prompts that reach training may be one of its training items.
        parent_seen = seen
        if parent_config != cfg["sft_config"]:
            parent_seen = {r.id for r in sft_training_records(parent, train_recs)[0]}
        assert_not_trained_on((row["record_id"] for row in rows), parent_seen, parent_config)
        run["data"] = {
            "prompt_mixture": counts,
            "prompts": len(rows),
            "dropped_too_long": too_long,
            "checked_disjoint_from": parent_config,
        }
        rollout_file = out / "rollouts.jsonl"

        def reward_fn(
            prompts: list[Any],
            completions: list[str],
            record_id: list[str],
            log_metric: Any = None,
            trainer_state: Any = None,
            **_: Any,
        ) -> list[float]:
            # `step` is the global step before this optimizer step, so rollouts of step k+1 carry step k.
            totals, parts = [], {"format": 0, "correct": 0, "false_refusal": 0, "hallucination": 0}
            step = trainer_state.global_step if trainer_state is not None else None
            with open(rollout_file, "a", encoding="utf-8") as f:
                for comp, rid in zip(completions, record_id, strict=True):
                    b = score(records[rid], comp, w_false_refusal=w_false_refusal)
                    totals.append(b.total)
                    for k in parts:
                        parts[k] += getattr(b, k)
                    f.write(
                        json.dumps(
                            {"step": step, "record_id": rid, **b.to_dict(), "completion": comp[:COMPLETION_LOG_CHARS]},
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
            if log_metric is not None and totals:
                for k, v in parts.items():
                    log_metric(f"reward/{k}_rate", v / len(totals))
            return totals

        base = AutoModelForCausalLM.from_pretrained(
            model_cfg["id"], revision=model_cfg["revision"], dtype=torch.bfloat16, device_map={"": 0}
        )
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base.enable_input_require_grads()
        model = PeftModel.from_pretrained(base, str(adapter), is_trainable=True)
        gargs = GRPOConfig(
            output_dir=str(ckpt_dir),
            num_generations=t["num_generations"],
            max_completion_length=t["max_completion_length"],
            temperature=t["temperature"],
            top_p=t["top_p"],
            beta=t["beta"],
            learning_rate=t["learning_rate"],
            lr_scheduler_type=t["lr_scheduler"],
            # The pinned transformers (5.25.1) has no `warmup_ratio`; a float in [0, 1) for `warmup_steps` is that ratio
            # of the total steps (TrainingArguments.get_warmup_steps, inherited by GRPOConfig).
            warmup_steps=t["warmup_ratio"],
            max_steps=t["max_steps"],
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
            use_vllm=False,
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
                raise RuntimeError(f"refusing to resume {resume.name}: config, rewards or parent adapter differ")
            step = saved["step"]
            # Rows logged after this checkpoint are produced again by the resumed run; drop them so each
            # step appears once. Rollouts generated for step k+1 carry step k (see reward_fn).
            run["resumed_from"] = {
                "checkpoint": resume.name,
                "step": step,
                "saved_git_sha": saved["git_sha"],
                "dropped_log_rows": truncate_jsonl(log_file, lambda row: row["step"] <= step),
                "dropped_rollout_rows": truncate_jsonl(
                    rollout_file, lambda row: row["step"] is None or row["step"] < step
                ),
            }
            save_run()

        trainer = GRPOTrainer(
            model=model,
            reward_funcs=[reward_fn],
            args=gargs,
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
