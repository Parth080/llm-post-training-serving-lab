"""Compare held-out evaluation directories with a paired bootstrap on the same item IDs.

Usage: python scripts/compare_ablations.py BASELINE_EVAL_DIR VARIANT_EVAL_DIR
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path


def load(folder):
    run = json.loads((folder / "run.json").read_text())
    rows = [json.loads(line) for line in (folder / "predictions.jsonl").open()]
    if run["status"] != "complete" or run["n_items"] != len(rows) or len(rows) != len({r["id"] for r in rows}):
        raise ValueError(f"incomplete or duplicate rows in {folder}")
    return run, {r["id"]: r for r in rows}


def summarize(old, new, ids, metric):
    baseline = [int(metric(old[i])) for i in ids]
    variant = [int(metric(new[i])) for i in ids]
    n = len(ids)
    counts = Counter(b - a for a, b in zip(baseline, variant, strict=True))
    rng = random.Random(0)
    deltas = sorted(
        sum(rng.choices((-1, 0, 1), weights=(counts[-1], counts[0], counts[1]), k=n)) / n for _ in range(2000)
    )
    return {
        "n": n,
        "baseline_count": sum(baseline),
        "variant_count": sum(variant),
        "delta_pp": round(100 * (sum(variant) - sum(baseline)) / n, 3),
        "ci95_pp": [round(100 * deltas[50], 3), round(100 * deltas[1950], 3)],
        "true_to_false": counts[-1],
        "false_to_true": counts[1],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("variant", type=Path)
    args = parser.parse_args()
    a, old = load(args.baseline)
    b, new = load(args.variant)
    for key in ("decoding", "mode", "eval_manifest"):
        if a[key] != b[key]:
            raise ValueError(f"evaluation settings differ: {key}")
    if a["model"] != b["model"] or old.keys() != new.keys():
        raise ValueError("model, precision, or evaluation item IDs differ")
    ids = sorted(old)

    def correct(row):
        return row["correct"]

    filters = {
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
    result = {
        name: summarize(old, new, [i for i in ids if filter_(old[i])], metric)
        for name, (filter_, metric) in filters.items()
    }
    print(json.dumps({"baseline": a["run_id"], "variant": b["run_id"], "metrics": result}, indent=2))


if __name__ == "__main__":
    main()
