"""Every git-tracked file must be free of credentials; the scanner itself must catch them."""

import subprocess
from pathlib import Path

import pytest

from llm_lab.secrets_scan import find_secrets, scan_paths

ROOT = Path(__file__).resolve().parents[1]


def tracked_files() -> list[Path]:
    try:
        out = subprocess.run(["git", "-C", str(ROOT), "ls-files"], capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    return [ROOT / line for line in out.splitlines() if (ROOT / line).is_file()]


def test_no_credentials_in_tracked_files():
    assert scan_paths(tracked_files(), ROOT) == []


@pytest.mark.parametrize(
    "text",
    [
        "token=hf_" + "a1B2" * 9,
        "KGAT_" + "0123456789abcdef" * 2,
        "ghp_" + "x" * 36,
        "-----BEGIN " + "OPENSSH PRIVATE KEY-----",  # split so this file itself stays clean
    ],
)
def test_scanner_detects_credentials(text):
    assert find_secrets(text)


def test_scanner_ignores_prefix_mentions():
    assert find_secrets("the new KGAT_ style token; set HF_TOKEN in Kaggle") == []
