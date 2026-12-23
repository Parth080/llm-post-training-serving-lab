"""Detect credentials before anything leaves the machine (git, Kaggle bundle, HF upload).

Pattern-based: catches Hugging Face, Kaggle, GitHub and private-key formats. Callers
that know an actual secret value should also check for it literally.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path

SECRET_PATTERNS = {
    "huggingface_token": re.compile(r"\bhf_[A-Za-z0-9]{30,}"),
    "kaggle_token": re.compile(r"\bKGAT_[A-Za-z0-9]{20,}"),
    "github_token": re.compile(r"\b(gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,})"),
    "private_key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
}
# `.env.example` is the committed template with placeholders; every other env file is treated as secret.
SECRET_FILENAMES = re.compile(
    r"(^|/)(\.env(\.(?!example$).*)?|.*\.env|id_rsa.*|.*\.pem|kaggle\.json|credentials\.json)$"
)


def find_secrets(text: str) -> list[str]:
    return [name for name, pat in SECRET_PATTERNS.items() if pat.search(text)]


def scan_paths(paths: Iterable[Path], root: Path) -> list[tuple[str, str]]:
    """(relative path, finding) for every suspicious file name or content."""
    findings = []
    for p in paths:
        rel = p.relative_to(root).as_posix()
        if SECRET_FILENAMES.search(rel):
            findings.append((rel, "secret_filename"))
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        findings += [(rel, f) for f in find_secrets(text)]
    return findings
