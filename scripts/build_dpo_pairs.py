"""Grade policy samples and build the DPO pair set (runs on the laptop, CPU only).

    uv run python scripts/build_dpo_pairs.py --config configs/dpo.toml --samples PATH/samples.jsonl --out-dir DIR

Writes <out-dir>/pairs.jsonl and <out-dir>/summary.json:
- how the policy did on the sampled prompts (outcome counts over all samples)
- pairs per rejection category and source
- pairs dropped because prompt + reply would not fit `max_length` (dropped, never truncated)
"""

from __future__ import annotations

import argparse
import json
import sys
import tomllib
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_lab.dpo_pairs import (  # noqa: E402
    assert_direction_balanced,
    balance_abstain_direction,
    direction_counts,
    pairs_for_record,
    select_balanced,
)
from llm_lab.records import read_records  # noqa: E402
from llm_lab.sft_data import render_prompt  # noqa: E402
from llm_lab.verify import ModelOutput, verify  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--samples", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--records-dir", default=str(ROOT / "artifacts" / "data" / "data-v1" / "records"))
    args = ap.parse_args()
    cfg = tomllib.loads(Path(args.config).read_text())
    sft = tomllib.loads((ROOT / cfg["sft_config"]).read_text())
    pc = cfg["pairs"]
    records = {r.id: r for r in read_records(Path(args.records_dir) / "train.jsonl")}

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(sft["model"]["id"], revision=sft["model"]["revision"])

    policy_outcomes: Counter = Counter()
    truncated_samples = 0
    candidates = []
    with open(args.samples, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    for row in rows:
        rec = records[row["id"]]
        for s, fr in zip(row["samples"], row["finish_reasons"], strict=True):
            policy_outcomes[(rec.task, verify(rec, ModelOutput(s, finish_reason=fr)).outcome)] += 1
            truncated_samples += fr == "length"
        candidates += pairs_for_record(
            rec, row["samples"], seed=cfg["seed"], max_pairs=pc["max_pairs_per_prompt"], synthetic=pc["synthetic"]
        )

    def fits(p) -> bool:
        n_prompt = len(tok(render_prompt(tok, records[p.record_id]), add_special_tokens=False)["input_ids"])
        longest = max(len(tok(t, add_special_tokens=False)["input_ids"]) for t in (p.chosen, p.rejected))
        return n_prompt + longest + 1 <= pc["max_length"]

    fitting = [p for p in candidates if fits(p)]
    keep, summary = select_balanced(fitting, pc["caps"], cfg["seed"])
    if pc.get("balance_abstain_direction"):
        keep, direction_report = balance_abstain_direction(keep, cfg["seed"])
        assert_direction_balanced(keep)  # hard gate: an imbalanced set never reaches training
        summary.update(
            {
                "pairs": len(keep),
                "direction_balance": direction_report,
                "by_category": dict(Counter(p.rejected_category for p in keep)),
                "chosen_from_reference": sum(p.chosen_source == "reference" for p in keep),
                "by_category_and_source": {
                    f"{c}|{src}": n
                    for (c, src), n in sorted(Counter((p.rejected_category, p.rejected_source) for p in keep).items())
                },
            }
        )
    summary["abstain_direction_final"] = direction_counts(keep)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "pairs.jsonl", "w", encoding="utf-8") as f:
        for p in keep:
            f.write(json.dumps(p.to_dict(), ensure_ascii=False) + "\n")
    summary.update(
        {
            "samples_file": str(args.samples),
            "policy_outcomes_by_task": {f"{t}|{o}": n for (t, o), n in sorted(policy_outcomes.items())},
            "policy_samples_cut_at_token_limit": truncated_samples,
            "candidates": len(candidates),
            "dropped_too_long": len(candidates) - len(fitting),
            "config": cfg,
        }
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in ("pairs", "by_category", "chosen_from_reference", "dropped_too_long")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
