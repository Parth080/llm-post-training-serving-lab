"""Committed files must not contain the owner's account names, token locations or dollar costs.

Account values are read from the gitignored .env (LLM_LAB_*), so this test knows what to look for
without the repo itself naming them. On a checkout without .env that part is skipped.
"""

import re
import subprocess
from pathlib import Path

import pytest

from llm_lab.local_settings import personal_values

ROOT = Path(__file__).resolve().parents[1]


def tracked_text_files() -> list[Path]:
    try:
        out = subprocess.run(["git", "-C", str(ROOT), "ls-files"], capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    skip = (".lock", ".png", ".jpg", ".safetensors")
    return [ROOT / f for f in out.splitlines() if (ROOT / f).is_file() and not f.endswith(skip)]


def test_no_account_names_in_committed_files():
    values = personal_values()
    if not values:
        pytest.skip("no .env with LLM_LAB_* settings on this machine")
    hits = []
    for p in tracked_text_files():
        text = p.read_text(encoding="utf-8", errors="ignore").lower()
        hits += [str(p.relative_to(ROOT)) for v in values if v.lower() in text]
    assert hits == [], f"personal account values found in committed files: {sorted(set(hits))}"


def test_no_dollar_costs_in_docs():
    pattern = re.compile(r"\$\s?\d")
    hits = []
    for p in tracked_text_files():
        if p.suffix in (".md", ".json") and p.parts[-2:-1] in (("docs",),):
            text = p.read_text(encoding="utf-8", errors="ignore")
            hits += [f"{p.name}:{i + 1}" for i, line in enumerate(text.splitlines()) if pattern.search(line)]
    assert hits == [], f"dollar figures in docs (keep costs private): {hits}"
