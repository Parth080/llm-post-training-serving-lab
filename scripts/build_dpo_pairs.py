"""Grade policy samples and build the DPO pair set (CPU only).

    uv run python scripts/build_dpo_pairs.py --config CONFIG --samples FILE --out-dir DIR [--records-dir DIR]

CONFIG is the DPO config the samples were drawn with (configs/dpo_v2.toml, dpo_large.toml, ...); its
[pairs] table sets the caps, the length limit and whether abstain directions are balanced. FILE is the
samples.jsonl written by scripts/sample_policy.py.

Writes <out-dir>/pairs.jsonl and <out-dir>/summary.json:
- how the policy did on the sampled prompts (outcome counts over all samples)
- pairs per rejection category and source
- pairs dropped because prompt + reply would not fit `max_length` (dropped, never truncated)
"""

from __future__ import annotations

import argparse
import json
import tomllib
from collections import Counter
from pathlib import Path

# _common (in this folder) also puts src/ on sys.path for the llm_lab imports.
from _common import DEFAULT_RECORDS_DIR, ROOT, records_file, require_file
from llm_lab.dpo_pairs import (
    Pair,
    assert_direction_balanced,
    balance_abstain_direction,
    direction_counts,
    pairs_for_record,
    select_balanced,
)
from llm_lab.records import read_records
from llm_lab.sft_data import render_prompt
from llm_lab.verify import ModelOutput, verify


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="DPO config the samples were drawn with")
    ap.add_argument("--samples", required=True, help="samples.jsonl from scripts/sample_policy.py")
    ap.add_argument("--out-dir", required=True, help="pairs.jsonl and summary.json are written here")
    ap.add_argument("--records-dir", default=str(DEFAULT_RECORDS_DIR), help="records from scripts/prepare_data.py")
    args = ap.parse_args()
    cfg = tomllib.loads(Path(args.config).read_text())
    sft = tomllib.loads((ROOT / cfg["sft_config"]).read_text())
    pc = cfg["pairs"]
    samples_path = require_file(args.samples, "sample the policy first with scripts/sample_policy.py")
    records = {r.id: r for r in read_records(records_file(args.records_dir, "train"))}

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(sft["model"]["id"], revision=sft["model"]["revision"])

    policy_outcomes: Counter = Counter()
    truncated_samples = 0
    candidates = []
    with open(samples_path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    for row in rows:
        rec = records[row["id"]]
        for s, fr in zip(row["samples"], row["finish_reasons"], strict=True):
            policy_outcomes[(rec.task, verify(rec, ModelOutput(s, finish_reason=fr)).outcome)] += 1
            truncated_samples += fr == "length"
        candidates += pairs_for_record(
            rec, row["samples"], seed=cfg["seed"], max_pairs=pc["max_pairs_per_prompt"], synthetic=pc["synthetic"]
        )

    def fits(p: Pair) -> bool:
        # prompt + longer reply + the end token TRL appends must fit; over-long pairs are dropped, never cut.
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
