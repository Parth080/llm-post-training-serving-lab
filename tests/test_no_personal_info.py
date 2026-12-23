"""Tracked files must not identify the owner's accounts, machines or spending.

Two layers:

- Generic checks that run everywhere (CI and fresh clones included): no email addresses, no home
  directory paths and no dollar figures in prose and configs.
- An exact check against the account values in the local, gitignored `.env`. It runs only where a
  `.env` exists, because those values are deliberately not written anywhere in the repository.
"""

import re
import subprocess
from pathlib import Path

import pytest

from llm_lab.settings import account_values

ROOT = Path(__file__).resolve().parents[1]
BINARY = (".lock", ".png", ".jpg", ".jpeg", ".gif", ".safetensors", ".pdf")

EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
ALLOWED_EMAIL = re.compile(r"@(users\.noreply\.github\.com|example\.(com|org))$|^noreply@")
HOME_PATH = re.compile(r"(/Users/|/home/)(?!runner/|user/|<)[A-Za-z0-9_.-]+")
DOLLARS = re.compile(r"\$\s?\d")


def tracked_text_files() -> list[Path]:
    try:
        out = subprocess.run(["git", "-C", str(ROOT), "ls-files"], capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    return [ROOT / f for f in out.splitlines() if (ROOT / f).is_file() and not f.endswith(BINARY)]


def _lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8", errors="ignore").splitlines()


def test_tracked_files_are_listed():
    assert len(tracked_text_files()) > 20  # guards the checks below against silently scanning nothing


def test_no_email_addresses():
    hits = [
        f"{p.relative_to(ROOT)}:{i}: {m}"
        for p in tracked_text_files()
        for i, line in enumerate(_lines(p), 1)
        for m in EMAIL.findall(line)
        if not ALLOWED_EMAIL.search(m)
    ]
    assert hits == []


def test_no_home_directory_paths():
    hits = [
        f"{p.relative_to(ROOT)}:{i}"
        for p in tracked_text_files()
        for i, line in enumerate(_lines(p), 1)
        if HOME_PATH.search(line)
    ]
    assert hits == []


def test_no_dollar_figures_in_prose_or_configs():
    # Code and data may contain dollar amounts (a parser test for "$12.50", GSM8K answers); prose and configs may not.
    prose = (".md", ".toml", ".yml", ".yaml")
    docs = [p for p in tracked_text_files() if p.suffix in prose or p.name == ".env.example"]
    hits = [f"{p.relative_to(ROOT)}:{i}" for p in docs for i, line in enumerate(_lines(p), 1) if DOLLARS.search(line)]
    assert hits == []


def test_no_account_values_from_local_env():
    values = account_values()
    if not values:
        pytest.skip("no .env with account settings on this machine; generic checks above still ran")
    hits = sorted(
        {
            str(p.relative_to(ROOT))
            for p in tracked_text_files()
            for v in values
            if v.lower() in p.read_text(encoding="utf-8", errors="ignore").lower()
        }
    )
    assert hits == [], f"account values from .env found in tracked files: {hits}"


def test_account_values_parses_env_file(tmp_path):
    env = tmp_path / ".env"
    env.write_text(
        "# comment\nexport KAGGLE_USERNAME='someone-1'\nLLM_LAB_HF_REPO=owner-x/repo\nUNRELATED=abcdefgh\n",
        encoding="utf-8",
    )
    assert account_values(env) == ["owner-x", "owner-x/repo", "someone-1"]
