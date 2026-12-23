"""Pick GRPO prompts from a policy's samples: keep items where 1 to n-1 of the n samples are correct.

All-right or all-wrong groups have zero advantage under GRPO, so they teach nothing. CPU only.

    uv run python scripts/select_grpo_prompts.py --samples FILE --out FILE --source-run RUN_ID
        [--policy NAME] [--records-dir DIR]

    # e.g. the list behind configs/grpo_large*.toml:
    uv run python scripts/select_grpo_prompts.py --samples PATH/samples.jsonl --out data/grpo/prompts-large-v1.txt \
        --source-run samples-dpo-20261221T062355Z --policy SFT-large

The output is an id list (one record id per line, `#` header lines) for a GRPO config's `prompt_ids_file`.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

# _common (in this folder) also puts src/ on sys.path for the llm_lab imports.
from _common import DEFAULT_RECORDS_DIR, records_file, require_file
from llm_lab.records import read_records
from llm_lab.verify import ModelOutput, verify


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", required=True, help="samples.jsonl from scripts/sample_policy.py")
    ap.add_argument("--out", required=True, help="id list to write, e.g. data/grpo/prompts-X.txt")
    ap.add_argument("--source-run", required=True, help="sampling run id, recorded in the file header")
    ap.add_argument("--policy", default="SFT", help="policy name for the header")
    ap.add_argument("--records-dir", default=str(DEFAULT_RECORDS_DIR), help="records from scripts/prepare_data.py")
    args = ap.parse_args()

    samples_path = require_file(args.samples, "sample the policy first with scripts/sample_policy.py")
    records = {r.id: r for r in read_records(records_file(args.records_dir, "train"))}
    keep: list[str] = []
    spread: Counter[tuple[int, int]] = Counter()
    with open(samples_path, encoding="utf-8") as f:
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

    sizes = sorted({n for _, n in spread})
    # "1-3 of 4" for the usual 4 samples per prompt; the range follows the sample count actually seen.
    of_n = f"1-{sizes[0] - 1} of {sizes[0]}" if len(sizes) == 1 else "between 1 and n-1 of its n"
    header = [
        f"# GRPO prompts: train-split items where the {args.policy} policy got {of_n} samples right"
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
