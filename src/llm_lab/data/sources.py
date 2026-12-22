"""Pinned dataset sources and the role each one plays.

Every source file has exactly one role:

- "train_pool": may supply SFT data, DPO pairs, GRPO prompts and our validation split.
- "eval_only":  held-out test or benchmark data. Never used for training, preference
                construction, reward tuning or few-shot examples.

The split builder refuses to put an eval_only item into train or validation, so
separation is enforced by code instead of by convention.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

Role = Literal["train_pool", "eval_only"]


@dataclass(frozen=True)
class SourceFile:
    key: str  # short name used in record ids, e.g. "gsm8k-train"
    repo_id: str
    revision: str
    path: str  # file inside the dataset repo
    license: str
    role: Role
    original_split: str


GSM8K_REV = "740312add88f781978c0658806c59bc2815b9866"
SQUAD_REV = "3ffb306f725f7d2ce8394bc1873b24868140c412"
BFCL_REV = "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda"
XLAM_REV = "26d14ebfe18b1f7b524bd39b404b50af5dc97866"
MMLU_REV = "c30699e8356da336a370243923dbaf21066bb9fe"

# BFCL categories used: single-turn Python function calling that has ground truth, plus
# irrelevance (no tool fits, so the right reply is to abstain).
BFCL_WITH_ANSWERS = (
    "simple",
    "multiple",
    "parallel",
    "parallel_multiple",
    "live_simple",
    "live_multiple",
    "live_parallel",
    "live_parallel_multiple",
)
BFCL_IRRELEVANCE = ("irrelevance", "live_irrelevance")

SOURCES: tuple[SourceFile, ...] = (
    SourceFile(
        "gsm8k-train", "openai/gsm8k", GSM8K_REV, "main/train-00000-of-00001.parquet", "MIT", "train_pool", "train"
    ),
    SourceFile("gsm8k-test", "openai/gsm8k", GSM8K_REV, "main/test-00000-of-00001.parquet", "MIT", "eval_only", "test"),
    SourceFile(
        "squad2-train",
        "rajpurkar/squad_v2",
        SQUAD_REV,
        "squad_v2/train-00000-of-00001.parquet",
        "CC-BY-SA-4.0",
        "train_pool",
        "train",
    ),
    SourceFile(
        "squad2-dev",
        "rajpurkar/squad_v2",
        SQUAD_REV,
        "squad_v2/validation-00000-of-00001.parquet",
        "CC-BY-SA-4.0",
        "eval_only",
        "validation",
    ),
    SourceFile(
        "xlam",
        "Salesforce/xlam-function-calling-60k",
        XLAM_REV,
        "xlam_function_calling_60k.json",
        "CC-BY-4.0",
        "train_pool",
        "train",
    ),
    *(
        SourceFile(
            f"bfcl-{c}",
            "gorilla-llm/Berkeley-Function-Calling-Leaderboard",
            BFCL_REV,
            f"BFCL_v3_{c}.json",
            "Apache-2.0",
            "eval_only",
            "test",
        )
        for c in BFCL_WITH_ANSWERS + BFCL_IRRELEVANCE
    ),
    *(
        SourceFile(
            f"bfcl-{c}-answers",
            "gorilla-llm/Berkeley-Function-Calling-Leaderboard",
            BFCL_REV,
            f"possible_answer/BFCL_v3_{c}.json",
            "Apache-2.0",
            "eval_only",
            "test",
        )
        for c in BFCL_WITH_ANSWERS
    ),
    SourceFile("mmlu-test", "cais/mmlu", MMLU_REV, "all/test-00000-of-00001.parquet", "MIT", "eval_only", "test"),
)
SOURCE_BY_KEY = {s.key: s for s in SOURCES}


def fetch(source: SourceFile, cache_dir: str | Path) -> Path:
    """Download one pinned file (cached). Gated repos need the user's accepted terms and HF token."""
    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(
            source.repo_id, source.path, repo_type="dataset", revision=source.revision, cache_dir=str(cache_dir)
        )
    )
