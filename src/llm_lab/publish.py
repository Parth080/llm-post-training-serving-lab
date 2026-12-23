"""Publish run outputs to the HF model repo, after redacting anything credential-like.

Used by the Modal functions. The Kaggle runner keeps an inline copy so it can work
before the project code is unpacked.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

from llm_lab.secrets_scan import SECRET_PATTERNS


def hf_repo() -> str:
    """The HF model repo id, from the gitignored .env or the environment (LLM_LAB_HF_REPO)."""
    from llm_lab.settings import get

    return get("LLM_LAB_HF_REPO")


def scrub(folder: Path, token: str | None) -> list[str]:
    """Redact the live token and every credential pattern in all text files under `folder`."""
    redacted = []
    for p in folder.rglob("*"):
        if not p.is_file() or p.suffix in (".safetensors", ".pt", ".pth", ".bin"):
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        clean = text.replace(token, "[REDACTED]") if token else text
        for pat in SECRET_PATTERNS.values():
            clean = pat.sub("[REDACTED]", clean)
        if clean != text:
            p.write_text(clean, encoding="utf-8")
            redacted.append(str(p.relative_to(folder)))
    return redacted


# Byte-level forms of the common token formats (HF, Kaggle, GitHub), for binary files.
_CRED_BYTES = re.compile(rb"hf_[A-Za-z0-9]{30,}|KGAT_[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{30,}")


def assert_no_credentials(folder: Path) -> None:
    """Byte-level check of every file (pickles and weights included) for the live HF token or any credential."""
    token = (os.environ.get("HF_TOKEN") or "").encode()
    for p in folder.rglob("*"):
        if p.is_file():
            data = p.read_bytes()
            if (token and token in data) or _CRED_BYTES.search(data):
                raise RuntimeError(f"refusing to upload {p}: credential-like bytes found")


def publish_folder(folder: Path, path_in_repo: str, message: str) -> list[str]:
    """Scrub, then upload `folder` to `path_in_repo`. Returns the redacted files (normally empty)."""
    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN")
    redacted = scrub(folder, token)
    HfApi(token=token).upload_folder(
        repo_id=hf_repo(), folder_path=str(folder), path_in_repo=path_in_repo, commit_message=message
    )
    return redacted
