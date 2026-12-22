"""Pick GRPO prompts from a policy's samples: keep items where 1 to n-1 of the n samples are correct.

All-right or all-wrong groups have zero advantage under GRPO, so they teach nothing.
Runs on the laptop (CPU only).

    uv run python scripts/select_grpo_prompts.py --samples PATH/samples.jsonl --out data/grpo/prompts-X.txt \
        --source-run samples-dpo-... --policy "SFT-large"
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_lab.records import read_records  # noqa: E402
from llm_lab.verify import ModelOutput, verify  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--source-run", required=True, help="sampling run id, recorded in the file header")
    ap.add_argument("--policy", default="SFT", help="policy name for the header")
    ap.add_argument("--records-dir", default=str(ROOT / "artifacts" / "data" / "data-v1" / "records"))
    args = ap.parse_args()

    records = {r.id: r for r in read_records(Path(args.records_dir) / "train.jsonl")}
    keep, spread = [], Counter()
    with open(args.samples, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            rec = records[row["id"]]
            n_ok = sum(
                verify(rec, ModelOutput(s, finish_reason=fr)).correct
                for s, fr in zip(row["samples"], row["finish_reasons"], strict=True)
            )
            n = len(row["samples"])
            spread[(n_ok, n)] += 1
            if 0 < n_ok < n:
                keep.append(row["id"])

    header = [
        f"# GRPO prompts: train-split items where the {args.policy} policy got 1-3 of 4 samples right"
        f" (from {args.source_run}).",
        "# All-right or all-wrong groups give GRPO no learning signal, so they are left out.",
    ]
    Path(args.out).write_text("\n".join(header + keep) + "\n", encoding="utf-8")
    total = sum(spread.values())
    by_n = {f"{k[0]}/{k[1]}": v for k, v in sorted(spread.items())}
    print(json.dumps({"prompts": total, "kept": len(keep), "correct_of_n": by_n}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
