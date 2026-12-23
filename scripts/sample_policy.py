"""Sample several replies per training prompt from a policy (base + LoRA adapter) with vLLM (GPU only).

    python scripts/sample_policy.py --config CONFIG --adapter DIR --out-dir DIR
        [--records-dir DIR]      # default artifacts/data/data-v1/records (from scripts/prepare_data.py)
        [--limit N]              # smoke runs: only the first N prompts

CONFIG is a DPO config (configs/dpo_v2.toml, dpo_large.toml, ...): its `prompt_mixture` is sampled from
train-split items the `sft_config` run never trained on, so the samples show how the policy behaves on
prompts it has not memorised. Prompts longer than `sampling.max_prompt_tokens` are dropped (counted).
The prompts that are sampled must also be disjoint from the training set of the adapter's own SFT run
(`parent_sft_config`, default `sft_config`); any overlap stops the run before the model loads.

Output: <out-dir>/samples-<name>-<UTC>/samples.jsonl (one line per prompt: id, samples, finish_reasons)
and run.json. scripts/build_dpo_pairs.py and scripts/select_grpo_prompts.py read the samples.
"""

from __future__ import annotations

import argparse
import json
import time
import tomllib
from pathlib import Path

# _common (in this folder) also puts src/ on sys.path for the llm_lab imports.
from _common import (
    DEFAULT_RECORDS_DIR,
    ROOT,
    assert_not_trained_on,
    parent_sft_config,
    records_file,
    sft_training_records,
)
from llm_lab.evaluate import build_prompts
from llm_lab.records import read_records
from llm_lab.train_common import sample_mixture

GPU_MEMORY_UTILIZATION = 0.85  # same as evaluate.py's default
MAX_LORA_RANK = 64  # vLLM reserves LoRA buffers up to this rank; every adapter here is rank 8 or 16


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="DPO config with [prompt_mixture] and [sampling]")
    ap.add_argument("--adapter", required=True, help="LoRA adapter directory of the policy to sample")
    ap.add_argument("--out-dir", required=True, help="the run folder is created under this directory")
    ap.add_argument("--records-dir", default=str(DEFAULT_RECORDS_DIR), help="records from scripts/prepare_data.py")
    ap.add_argument("--limit", type=int, default=None, help="smoke runs: only the first N prompts")
    args = ap.parse_args()

    cfg = tomllib.loads(Path(args.config).read_text())
    sft_cfg = tomllib.loads((ROOT / cfg["sft_config"]).read_text())
    parent_config = parent_sft_config(cfg)
    s = cfg["sampling"]
    records = list(read_records(records_file(args.records_dir, "train")))
    sft_items, _ = sft_training_records(sft_cfg, records)
    seen = {r.id for r in sft_items}
    fresh = [r for r in records if r.id not in seen]
    prompts_recs, counts = sample_mixture(fresh, cfg["prompt_mixture"], cfg["seed"], "train")
    if args.limit:
        prompts_recs = prompts_recs[: args.limit]

    started = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    run_id = f"samples-{cfg['name']}-{started}"
    out = Path(args.out_dir) / run_id
    out.mkdir(parents=True, exist_ok=True)
    run = {
        "run_id": run_id,
        "stage": "sample",
        "config": cfg,
        "adapter": args.adapter,
        "prompt_mixture": counts,
        "excluded_sft_items": len(seen),
        "checked_disjoint_from": parent_config,
        "n_prompts": len(prompts_recs),
        "status": "running",
    }

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    from vllm.lora.request import LoRARequest

    model = sft_cfg["model"]
    tok = AutoTokenizer.from_pretrained(model["id"], revision=model["revision"])
    token_prompts = build_prompts(tok, prompts_recs, None)
    keep = [i for i, p in enumerate(token_prompts) if len(p) <= s["max_prompt_tokens"]]
    run["dropped_long_prompts"] = len(token_prompts) - len(keep)
    # Checked after the length filter, on the prompts that are actually sampled. For dpo_large this
    # matters: one of the 5,000 selected prompts is an SFT-large training item, and it is the one
    # prompt the length filter drops.
    parent_seen = seen
    if parent_config != cfg["sft_config"]:
        parent_cfg = tomllib.loads((ROOT / parent_config).read_text())
        parent_seen = {r.id for r in sft_training_records(parent_cfg, records)[0]}
    assert_not_trained_on((prompts_recs[i].id for i in keep), parent_seen, parent_config)
    llm = LLM(
        model=model["id"],
        revision=model["revision"],
        tokenizer_revision=model["revision"],
        dtype="bfloat16",
        max_model_len=s["max_prompt_tokens"] + s["max_tokens"],
        gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
        seed=cfg["seed"],
        enable_lora=True,
        max_lora_rank=MAX_LORA_RANK,
    )
    params = SamplingParams(
        n=s["n"], temperature=s["temperature"], top_p=s["top_p"], max_tokens=s["max_tokens"], seed=cfg["seed"]
    )
    t0 = time.time()
    outs = llm.generate(
        [TokensPrompt(prompt_token_ids=token_prompts[i]) for i in keep],
        params,
        lora_request=LoRARequest("policy", 1, args.adapter),
    )
    run["generate_seconds"] = round(time.time() - t0, 1)
    with open(out / "samples.jsonl", "w", encoding="utf-8") as f:
        for i, o in zip(keep, outs, strict=True):
            f.write(
                json.dumps(
                    {
                        "id": prompts_recs[i].id,
                        "samples": [c.text for c in o.outputs],
                        "finish_reasons": [c.finish_reason for c in o.outputs],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    run["generated_tokens"] = sum(len(c.token_ids) for o in outs for c in o.outputs)
    run["status"] = "complete"
    (out / "run.json").write_text(json.dumps(run, indent=2))
    print(json.dumps({k: run[k] for k in ("run_id", "n_prompts", "generate_seconds", "generated_tokens")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
