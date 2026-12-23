"""Helpers shared by the scripts in this folder: input checks, id lists, SFT training sets, provenance.

Scripts run as `python scripts/<name>.py`, so this folder is on `sys.path` and they import it as `_common`.
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from collections.abc import Callable, Iterable
from importlib import metadata
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_lab.records import TaskRecord  # noqa: E402
from llm_lab.settings import optional as optional_setting  # noqa: E402
from llm_lab.train_common import sample_mixture  # noqa: E402

DEFAULT_RECORDS_DIR = ROOT / "artifacts" / "data" / "data-v1" / "records"
DEFAULT_CKPT_ROOT = "/tmp/llm-lab/ckpt"  # Modal points LLM_LAB_CKPT_DIR at its volume instead
KEEP_CHECKPOINTS = 2  # newest complete checkpoints kept per run (locally and on the HF repo)
# bf16 needs compute capability 8.0+ (Ampere). A T4 (7.5) reports bf16 as "supported" through slow emulation.
NATIVE_BF16_CAPABILITY = (8, 0)
PREPARE_DATA = "run `uv run python scripts/prepare_data.py` first (it rebuilds data/manifests and the records)"
MAKE_EVAL_SUBSET = "run `uv run python scripts/make_eval_subset.py` first (after scripts/prepare_data.py)"


def checkpoint_dir(run_name: str) -> Path:
    """Where a run's checkpoints and final adapter go: $LLM_LAB_CKPT_DIR/<run_name> (outside runs/)."""
    return Path(optional_setting("LLM_LAB_CKPT_DIR", DEFAULT_CKPT_ROOT)) / run_name


def require_file(path: Path | str, hint: str) -> Path:
    """`path` if it is a file; otherwise exit with an actionable message instead of a bare FileNotFoundError."""
    path = Path(path)
    if not path.is_file():
        raise SystemExit(f"missing input {path}: {hint}")
    return path


def records_file(records_dir: Path | str, split: str) -> Path:
    """`<records_dir>/<split>.jsonl`, the full records written by prepare_data.py."""
    return require_file(Path(records_dir) / f"{split}.jsonl", PREPARE_DATA)


def data_summary(data_version: str) -> dict[str, Any]:
    """`data/manifests/<version>/summary.json`: split digests that go into every run identity."""
    return json.loads(
        require_file(ROOT / "data" / "manifests" / data_version / "summary.json", PREPARE_DATA).read_text()
    )


def read_id_list(path: Path | str) -> set[str]:
    """Record ids from a tracked id list (data/dpo/*.txt, data/grpo/*.txt): one per line, `#` lines are comments."""
    lines = require_file(path, "id lists under data/ are tracked in git; check the path in the config").read_text()
    return {x.strip() for x in lines.splitlines() if x.strip() and not x.startswith("#")}


def sft_training_records(sft_cfg: dict, records: Iterable[TaskRecord]) -> tuple[list[TaskRecord], dict[str, int]]:
    """The items an SFT config samples for training (before length filtering), honouring `exclude_ids_file`.

    train_sft.py trains on exactly this set (minus over-long items), so DPO/GRPO use it to check that
    their prompts were never SFT training items.
    """
    exclude = read_id_list(ROOT / sft_cfg["exclude_ids_file"]) if sft_cfg.get("exclude_ids_file") else set()
    pool = [r for r in records if r.id not in exclude]
    chosen, counts = sample_mixture(pool, sft_cfg["mixture"], sft_cfg["seed"], "train")
    if exclude and any(r.id in exclude for r in chosen):
        raise RuntimeError("an excluded id reached the SFT training mixture")
    return chosen, counts


def parent_sft_config(cfg: dict) -> str:
    """The SFT config that trained the adapter a DPO/GRPO config starts from.

    `sft_config` supplies the model, the data version and the prompt selection; `parent_sft_config` is set
    only when the starting adapter came from a different SFT run (e.g. SFT-large), so the prompts can be
    checked against what that run actually trained on.
    """
    return cfg.get("parent_sft_config", cfg["sft_config"])


def identity_config(cfg: dict) -> dict:
    """`cfg` without keys that only feed safety checks (`parent_sft_config`): they never change what is
    trained, so leaving them out keeps the identity of runs made before the key existed reproducible."""
    return {k: v for k, v in cfg.items() if k != "parent_sft_config"}


def assert_not_trained_on(prompt_ids: Iterable[str], parent_ids: set[str], parent_config: str) -> None:
    """Fail loudly if any prompt was a training item of the parent SFT run."""
    overlap = sorted(set(prompt_ids) & parent_ids)
    if overlap:
        raise RuntimeError(
            f"{len(overlap)} prompts were training items of the parent SFT run ({parent_config}), e.g. {overlap[:3]}"
        )


def truncate_jsonl(path: Path, keep: Callable[[dict], bool]) -> int:
    """Rewrite a JSONL log keeping only rows where `keep(row)`; returns how many rows were dropped.

    Used on resume: rows logged after the checkpoint being resumed are produced again, so they would
    otherwise appear twice.
    """
    if not path.exists():
        return 0
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    kept = [line for line in lines if keep(json.loads(line))]  # kept rows stay byte-identical
    path.write_text("".join(line + "\n" for line in kept), encoding="utf-8")
    return len(lines) - len(kept)


def git_sha() -> str | None:
    """HEAD of this checkout, or the GIT_SHA file that remote runners write next to an exported tree."""
    try:
        return subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        f = ROOT / "GIT_SHA"
        return f.read_text().strip() if f.exists() else None


def package_versions(names: Iterable[str]) -> dict[str, str | None]:
    """Python and package versions for the run record (None for packages that are not installed)."""
    out: dict[str, str | None] = {"python": platform.python_version()}
    for n in names:
        try:
            out[n] = metadata.version(n)
        except metadata.PackageNotFoundError:
            out[n] = None
    return out
