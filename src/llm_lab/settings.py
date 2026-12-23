"""Settings read from the environment or from a gitignored `.env` file in the repository root.

Account names, repo ids and credentials never live in the code. Every script reads them through
`get` (required) or `optional`, so a fresh clone fails with a clear message instead of silently
using someone else's account. `.env.example` lists every key with a placeholder.

Keys:
    LLM_LAB_HF_REPO            HF model repo that run outputs are published to (and restored from)
    HF_TOKEN                   Hugging Face token, from the shell environment or `hf auth login` (never from .env)
    LLM_LAB_INPUTS_REVISION    optional; repo revision of your uploaded inputs (`python -m llm_lab.artifacts upload`)
    KAGGLE_USERNAME            Kaggle account that owns the runner notebook and code bundle
    KAGGLE_API_TOKEN           Kaggle API token for that account
    LLM_LAB_KAGGLE_TOKEN_DATASET  optional private Kaggle dataset with the HF token (default: Kaggle Secrets)
    LLM_LAB_MODAL_PROFILE      optional; when set, the Modal app refuses any other active profile
    LLM_LAB_MONTHLY_CAP_USD    optional spend guard for Modal; needs LLM_LAB_USD_PER_GPU_HOUR
    LLM_LAB_USD_PER_GPU_HOUR   optional GPU price used for cost estimates and the spend guard
    LLM_LAB_CKPT_DIR           optional checkpoint root for training runs (default /tmp/llm-lab/ckpt)
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = ROOT / ".env"

# Values that identify an account. The privacy test checks that none of them appear in tracked files.
_ACCOUNT_KEYS = ("KAGGLE_USERNAME", "LLM_LAB_MODAL_PROFILE", "LLM_LAB_KAGGLE_TOKEN_DATASET", "LLM_LAB_HF_REPO")


def _dotenv(path: Path = ENV_FILE) -> dict[str, str]:
    """Parse `KEY=value` lines (an optional leading `export` and surrounding quotes are allowed)."""
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        key, sep, value = line.removeprefix("export ").partition("=")
        if sep:
            out[key.strip()] = value.strip().strip("'\"")
    return out


def optional(key: str, default: str | None = None) -> str | None:
    """The value from the environment, else from `.env`, else `default`. Empty strings count as unset."""
    return os.environ.get(key) or _dotenv().get(key) or default


def get(key: str) -> str:
    """Like `optional`, but stop with an actionable message when the key is missing."""
    value = optional(key)
    if not value:
        raise SystemExit(f"missing setting {key}: set it in the environment or in .env (see .env.example)")
    return value


def account_values(path: Path = ENV_FILE) -> list[str]:
    """Account-identifying values from `.env`, including the owner part of `owner/name` ids."""
    env = _dotenv(path)
    values: set[str] = set()
    for key, value in env.items():
        # Older local .env files named Kaggle accounts LLM_LAB_KAGGLE_USER*; keep checking those values too.
        if not value or not (key in _ACCOUNT_KEYS or key.startswith(("LLM_LAB_KAGGLE_USER", "KAGGLE_USERNAME"))):
            continue
        values.add(value)
        if "/" in value:
            values.add(value.split("/", 1)[0])
    return sorted(v for v in values if len(v) >= 5)
