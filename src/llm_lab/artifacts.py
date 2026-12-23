"""Restore the pinned Qwen experiment inputs from the private Hugging Face model repo."""

from __future__ import annotations

import argparse
import filecmp
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import snapshot_download

from llm_lab.settings import ROOT, get

REVISION = "0ed4dd7be3783b71d115d14bbfb5f633dce30aa2"  # model-repo commit holding the data-v1 inputs
DATA_VERSION = "data-v1"
MANIFESTS = f"data/manifests/{DATA_VERSION}"
RECORDS = f"data/{DATA_VERSION}/records"
SPLITS = ("train", "validation", "test", "regression")
METADATA = (
    *(f"{MANIFESTS}/{split}.jsonl" for split in SPLITS),
    f"{MANIFESTS}/summary.json",
    f"{MANIFESTS}/eval-core-v1.json",
    f"{MANIFESTS}/contamination_dropped.jsonl",
    "data/bench/adapter_probes.json",
    "data/dpo/prompts-v1.txt",
    "data/grpo/prompts-v1.txt",
    "data/grpo/prompts-large-v1.txt",
)


def restore_inputs(
    root: Path, repo: str, *, token: str | bool = True, metadata_only: bool = False, cache_dir: Path | None = None
) -> None:
    """Download the pinned inputs into `root` and verify them.

    Unless `metadata_only`, the record files must match the manifest's SHA-256 digests. A local file that already exists
    must be byte-identical to the pinned one, or this raises instead of overwriting it. New
    files are written atomically (staged, then renamed).
    """
    sources = METADATA if metadata_only else (*METADATA, *(f"{RECORDS}/{split}.jsonl" for split in SPLITS))
    cache = cache_dir if cache_dir is not None else root / "artifacts" / "hf-cache"
    snapshot = Path(snapshot_download(repo, revision=REVISION, token=token, cache_dir=cache, allow_patterns=sources))
    if not metadata_only:
        summary = json.loads((snapshot / MANIFESTS / "summary.json").read_text())
        for split, info in summary["outputs"].items():
            with (snapshot / RECORDS / f"{split}.jsonl").open("rb") as record_file:
                digest = hashlib.file_digest(record_file, "sha256").hexdigest()
            if digest != info["records_sha256"]:
                raise RuntimeError(f"{split} records do not match the {DATA_VERSION} manifest")
    for name in sources:
        source = snapshot / name
        if not source.is_file():
            raise RuntimeError(f"experiment input missing from the pinned revision: {name}")
        target = root / "artifacts" / name if name.startswith(f"{RECORDS}/") else root / name
        if target.exists():
            if not filecmp.cmp(source, target, shallow=False):
                raise RuntimeError(f"local input differs from the pinned revision: {target}")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=target.parent) as temp:
            staged = Path(temp) / target.name
            shutil.copyfile(source, staged)
            staged.replace(target)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-only", action="store_true", help="skip the full record files")
    args = parser.parse_args()
    restore_inputs(ROOT, get("LLM_LAB_HF_REPO"), metadata_only=args.metadata_only)
    print(f"Restored verified inputs from {REVISION}")


if __name__ == "__main__":
    main()
