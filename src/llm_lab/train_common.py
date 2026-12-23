"""Shared training helpers: mixture sampling, run identity, checkpoint publishing and resume.

Checkpoint protocol (same for SFT, DPO and GRPO):
- Every save writes identity.json into the checkpoint folder: `identity()` (config and
  data digests, git sha) plus the global step, which the training script adds at save time.
- The folder is uploaded to the HF repo under checkpoints/<run_name>/checkpoint-<step>/.
- A COMPLETE marker is uploaded only after every file is synced. A checkpoint without
  the marker is ignored.
- On start, the newest complete checkpoint (local or HF) is resumed, but only if its
  identity matches the current config and data. A mismatch aborts instead of silently
  mixing runs.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from llm_lab.data.splits import source_key
from llm_lab.records import TaskRecord

COMPLETE = "COMPLETE"
IDENTITY = "identity.json"


def stratum(r: TaskRecord) -> str:
    """e.g. "xlam:tool_call", "xlam:abstain", "squad2-train:answerable", "gsm8k-train:answer"."""
    if r.answerable is not None:
        return f"{source_key(r)}:{'answerable' if r.answerable else 'unanswerable'}"
    return f"{source_key(r)}:{r.expected.kind}"


def sample_mixture(
    records: Iterable[TaskRecord], mixture: dict[str, int], seed: int, split: str
) -> tuple[list[TaskRecord], dict[str, int]]:
    """Hash-ordered, deterministic sample of `mixture[stratum]` items per stratum from one split."""
    pools: dict[str, list[TaskRecord]] = {}
    for r in records:
        if r.split == split and r.reference is not None:
            pools.setdefault(stratum(r), []).append(r)
    out: list[TaskRecord] = []
    counts: dict[str, int] = {}
    for key, n in mixture.items():
        pool = sorted(pools.get(key, []), key=lambda r: hashlib.sha256(f"{seed}:{r.id}".encode()).hexdigest())
        if len(pool) < n:
            raise ValueError(f"mixture asks for {n} of {key}, only {len(pool)} available in {split}")
        out += pool[:n]
        counts[key] = n
    return out, counts


def digest(obj: Any) -> str:
    """SHA-256 of `obj` as canonical JSON (sorted keys; non-JSON values via str)."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def identity(config: dict, data_summary: dict, git_sha: str | None) -> dict:
    """What a checkpoint must share with the current run to be resumed (see `same_run`).

    `data_summary` is the data manifest summary (data/manifests/<version>/summary.json).
    The step is not included; callers add it when writing identity.json.
    """
    return {
        "config_sha256": digest(config),
        "data_version": data_summary["version"],
        "data_train_manifest_sha256": data_summary["outputs"]["train"]["manifest_sha256"],
        "data_validation_manifest_sha256": data_summary["outputs"]["validation"]["manifest_sha256"],
        "git_sha": git_sha,
    }


def same_run(a: dict, b: dict) -> bool:
    """Config and data must match to resume; code (git sha) may differ and is only recorded."""
    keys = ("config_sha256", "data_version", "data_train_manifest_sha256", "data_validation_manifest_sha256")
    return all(a.get(k) == b.get(k) for k in keys)


_CKPT = re.compile(r"checkpoint-(\d+)$")


def latest_complete_local(output_dir: Path) -> Path | None:
    """Newest `checkpoint-N` folder under `output_dir` that has a COMPLETE marker."""
    done = [p for p in output_dir.glob("checkpoint-*") if (p / COMPLETE).exists() and _CKPT.search(p.name)]
    return max(done, key=lambda p: int(_CKPT.search(p.name).group(1)), default=None)


def latest_complete_on_hub(files: Iterable[str], run_name: str) -> str | None:
    """Newest `checkpoints/<run>/checkpoint-N` prefix whose COMPLETE marker exists in the repo listing."""
    prefix = f"checkpoints/{run_name}/"
    steps = []
    for f in files:
        if f.startswith(prefix) and f.endswith(f"/{COMPLETE}"):
            m = _CKPT.search(f[: -len(COMPLETE) - 1])
            if m:
                steps.append(int(m.group(1)))
    return f"{prefix}checkpoint-{max(steps)}" if steps else None
