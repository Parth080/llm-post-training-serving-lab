"""Personal settings (accounts, repo ids, budget) read from the gitignored `.env` or the environment.

Nothing personal is hard-coded in the project: each value must come from `.env` in the repo root
or from an environment variable of the same name. A missing value stops the script with a clear
message instead of falling back to someone's account.

Keys:
    LLM_LAB_HF_REPO               HF model repo that holds data, runs and adapters
    LLM_LAB_MODAL_PROFILE         the only Modal profile the Modal app may use
    LLM_LAB_MONTHLY_CAP_USD       Modal spend cap for the workspace, per month
    LLM_LAB_USD_PER_GPU_HOUR      rate used for cost estimates
    LLM_LAB_KAGGLE_USER_2 / _3    Kaggle runner accounts for the approved credential slots
    LLM_LAB_KAGGLE_TOKEN_DATASET  private Kaggle dataset holding the HF token (fallback to Kaggle Secrets)
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _dotenv() -> dict[str, str]:
    path = ROOT / ".env"
    out: dict[str, str] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            key, sep, value = line.partition("=")
            if sep and not key.strip().startswith("#"):
                out[key.strip()] = value.strip().strip("'\"")
    return out


def get(key: str) -> str:
    value = os.environ.get(key) or _dotenv().get(key)
    if not value:
        raise SystemExit(f"missing setting {key}: add it to .env (gitignored) or the environment")
    return value


def personal_values() -> list[str]:
    """Account-identifying values that must never appear in committed files (empty if no .env)."""
    env = _dotenv()
    vals = set()
    for key in (
        "LLM_LAB_MODAL_PROFILE",
        "LLM_LAB_KAGGLE_USER",
        "LLM_LAB_KAGGLE_USER_2",
        "LLM_LAB_KAGGLE_USER_3",
        "LLM_LAB_KAGGLE_TOKEN_DATASET",
    ):
        if env.get(key):
            vals.add(env[key])
    for key in ("LLM_LAB_HF_REPO", "LLM_LAB_KAGGLE_TOKEN_DATASET"):
        if env.get(key) and "/" in env[key]:
            vals.add(env[key].split("/", 1)[0])  # the account part of "<account>/<name>"
    return sorted(v for v in vals if len(v) >= 5)
