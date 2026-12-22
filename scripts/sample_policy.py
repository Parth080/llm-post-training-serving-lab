"""Sample several replies per training prompt from a policy (base + adapter) with vLLM.

    python scripts/sample_policy.py --config configs/dpo.toml --adapter PATH --out-dir DIR

Prompts come from the train split only, excluding every item the SFT run trained on, so
the samples show how the policy behaves on prompts it has not memorised. Output:
<out-dir>/<run_id>/samples.jsonl (one line per prompt: id, samples, finish_reasons) and run.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_lab.evaluate import build_prompts  # noqa: E402
from llm_lab.records import read_records  # noqa: E402
from llm_lab.train_common import sample_mixture  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--records-dir", default=str(ROOT / "artifacts" / "data" / "data-v1" / "records"))
    ap.add_argument("--limit", type=int, default=None, help="smoke runs: only the first N prompts")
    args = ap.parse_args()

    cfg = tomllib.loads(Path(args.config).read_text())
    sft_cfg = tomllib.loads((ROOT / cfg["sft_config"]).read_text())
    s = cfg["sampling"]
    records = list(read_records(Path(args.records_dir) / "train.jsonl"))
    sft_items, _ = sample_mixture(records, sft_cfg["mixture"], sft_cfg["seed"], "train")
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
    llm = LLM(
        model=model["id"],
        revision=model["revision"],
        tokenizer_revision=model["revision"],
        dtype="bfloat16",
        max_model_len=s["max_prompt_tokens"] + s["max_tokens"],
        gpu_memory_utilization=0.85,
        seed=cfg["seed"],
        enable_lora=True,
        max_lora_rank=64,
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
