"""Compare two evaluation runs with a paired bootstrap on the same item ids (CPU only).

    uv run python scripts/compare_ablations.py BASELINE_EVAL_DIR VARIANT_EVAL_DIR

Each directory is an evaluate.py run folder (run.json + predictions.jsonl). Both runs must use the
same eval manifest, mode, decoding and base model. For each slice the script prints the two counts, the
difference in percentage points and a 95% interval from a paired bootstrap: per item the change is
-1, 0 or +1, and resampling those changes with replacement gives the spread of the mean change. A slice
with no items reports n = 0 and null statistics.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

N_BOOTSTRAP = 2000
CI_LEVEL = 0.95
SEED = 0  # fixed, so the printed intervals are reproducible

Row = dict[str, Any]


def load(folder: Path) -> tuple[dict[str, Any], dict[str, Row]]:
    """run.json and the predictions by item id; refuses incomplete runs and duplicate rows."""
    if not (folder / "run.json").is_file() or not (folder / "predictions.jsonl").is_file():
        raise SystemExit(f"{folder} is not an evaluation run folder (run.json + predictions.jsonl from evaluate.py)")
    run = json.loads((folder / "run.json").read_text())
    with (folder / "predictions.jsonl").open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    if run["status"] != "complete" or run["n_items"] != len(rows) or len(rows) != len({r["id"] for r in rows}):
        raise ValueError(f"incomplete or duplicate rows in {folder}")
    return run, {r["id"]: r for r in rows}


def summarize(old: dict[str, Row], new: dict[str, Row], ids: list[str], metric: Callable[[Row], bool]) -> dict:
    """Counts, delta and paired-bootstrap interval of `metric` over `ids` (baseline `old`, variant `new`)."""
    baseline = [int(metric(old[i])) for i in ids]
    variant = [int(metric(new[i])) for i in ids]
    n = len(ids)
    counts = Counter(b - a for a, b in zip(baseline, variant, strict=True))
    if n == 0:
        return {
            "n": 0,
            "baseline_count": 0,
            "variant_count": 0,
            "delta_pp": None,
            "ci95_pp": None,
            "true_to_false": 0,
            "false_to_true": 0,
        }
    rng = random.Random(SEED)
    # Resampling n per-item changes with replacement = drawing from their empirical distribution.
    deltas = sorted(
        sum(rng.choices((-1, 0, 1), weights=(counts[-1], counts[0], counts[1]), k=n)) / n for _ in range(N_BOOTSTRAP)
    )
    lo = round(N_BOOTSTRAP * (1 - CI_LEVEL) / 2)  # 50 of 2,000
    return {
        "n": n,
        "baseline_count": sum(baseline),
        "variant_count": sum(variant),
        "delta_pp": round(100 * (sum(variant) - sum(baseline)) / n, 3),
        "ci95_pp": [round(100 * deltas[lo], 3), round(100 * deltas[N_BOOTSTRAP - lo], 3)],
        "true_to_false": counts[-1],
        "false_to_true": counts[1],
    }


def correct(row: Row) -> bool:
    return row["correct"]


# slice name -> (which items belong to the slice, what counts as a success)
SLICES: dict[str, tuple[Callable[[Row], bool], Callable[[Row], bool]]] = {
    "overall_pass": (lambda r: True, correct),
    "tool_use_pass": (lambda r: r["task"] == "tool_use", correct),
    "math_pass": (lambda r: r["task"] == "math", correct),
    "mmlu_pass": (lambda r: r["task"] == "regression", correct),
    "squad_pass": (lambda r: r["source"] == "squad2-dev", correct),
    "squad_wrong_refusal": (
        lambda r: r["source"] == "squad2-dev" and r["expected_kind"] != "abstain",
        lambda r: r["outcome"] == "false_refusal",
    ),
    "squad_correct_abstention": (
        lambda r: r["source"] == "squad2-dev" and r["expected_kind"] == "abstain",
        correct,
    ),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("baseline", type=Path, help="evaluation run folder of the baseline")
    parser.add_argument("variant", type=Path, help="evaluation run folder of the variant")
    args = parser.parse_args()
    a, old = load(args.baseline)
    b, new = load(args.variant)
    for key in ("decoding", "mode", "eval_manifest"):
        if a[key] != b[key]:
            raise ValueError(f"evaluation settings differ: {key}")
    if a["model"] != b["model"] or old.keys() != new.keys():
        raise ValueError("model, precision, or evaluation item IDs differ")
    ids = sorted(old)
    result = {
        name: summarize(old, new, [i for i in ids if in_slice(old[i])], metric)
        for name, (in_slice, metric) in SLICES.items()
    }
    print(json.dumps({"baseline": a["run_id"], "variant": b["run_id"], "metrics": result}, indent=2))


if __name__ == "__main__":
    main()
