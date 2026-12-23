"""Experiment inputs: verify them, publish them to a Hugging Face model repo, and restore them from it.

The inputs are the data-v1 split manifests, the frozen evaluation subset and the full task records.
scripts/prepare_data.py and scripts/make_eval_subset.py rebuild them bit-exactly from the pinned public
datasets, and their SHA-256 digests are fixed below, so inputs restored from any repo are checked
against the same data. The small id lists under data/dpo, data/grpo and data/bench are tracked in git
and travel with the code instead.

Remote runners (Modal, Kaggle) restore the inputs from LLM_LAB_HF_REPO at LLM_LAB_INPUTS_REVISION, so
the GPU side never depends on files that only exist on one laptop:

    uv run python -m llm_lab.artifacts upload                    # publish local inputs; prints the revision
    uv run python -m llm_lab.artifacts restore [--metadata-only] # fetch and verify them into this checkout
"""

from __future__ import annotations

import argparse
import filecmp
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from llm_lab import settings

DATA_VERSION = "data-v1"
MANIFESTS = f"data/manifests/{DATA_VERSION}"
RECORDS = f"data/{DATA_VERSION}/records"  # path inside the HF repo; locally under artifacts/
SPLITS = ("train", "validation", "test", "regression")
# The model-repo commit that holds the inputs used for the published runs. Anyone publishing their own
# copy with `upload` sets LLM_LAB_INPUTS_REVISION to the revision it prints.
PUBLISHED_REVISION = "0ed4dd7be3783b71d115d14bbfb5f633dce30aa2"

# SHA-256 of every deterministic input file. summary.json is checked through its "outputs" block only,
# because it also records the wall-clock time of the build.
EXPECTED_SHA256 = {
    f"{MANIFESTS}/train.jsonl": "9938dc13437e510c402b199b8e218d05b0feacb32023b997507faa32b9ebe5b8",
    f"{MANIFESTS}/validation.jsonl": "c3ede762ec3193a88abb1760fa31980dec3f53c9122b82f1f0ef9cabdbcbc6a5",
    f"{MANIFESTS}/test.jsonl": "288762c5ce27cf1c5574f3e96b08fcb21fba3356e912960fe5715198e9529119",
    f"{MANIFESTS}/regression.jsonl": "11308780e1cc859ac400e2edbfdff8b5c6c60fecb8bf26c8b1808598ae05e8a3",
    f"{MANIFESTS}/eval-core-v1.json": "48914e254b96c0524cd075aa590154f946fc5d3ba854034e92c1906a9a2cb523",
    f"{MANIFESTS}/contamination_dropped.jsonl": "7d6c204e26b2cea40e59013e7611eaabbd795debb599e445c093227fa3e7036c",
    f"{RECORDS}/train.jsonl": "3a11bf80a75ed587971bb7c0f04b88d8eae41afb7d7b275ebb787eece79c78b9",
    f"{RECORDS}/validation.jsonl": "336416e6036520dfe5f93b057f0b7febcd8037c769914a4810f6e5b803db49fc",
    f"{RECORDS}/test.jsonl": "e6fd63cd0c54a24f39561968092bd70fc55f151876b495bff24045bcbae2fa3c",
    f"{RECORDS}/regression.jsonl": "e0d0b5821f6662165c181921a9c060c2eb5e07c5bd600eb99c46b947436f47bf",
}
SUMMARY = f"{MANIFESTS}/summary.json"
METADATA = (*(name for name in EXPECTED_SHA256 if name.startswith(MANIFESTS)), SUMMARY)
RECORD_FILES = tuple(name for name in EXPECTED_SHA256 if name.startswith(RECORDS))


def local_path(root: Path, name: str) -> Path:
    """Where an input lives in a checkout: records under artifacts/ (gitignored), the rest under data/."""
    return root / "artifacts" / name if name.startswith(f"{RECORDS}/") else root / name


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_inputs(base: Path, names: tuple[str, ...], *, layout: str = "repo") -> None:
    """Raise unless every named input exists under `base` with its expected digest.

    `layout="repo"` reads paths as they are in the HF repo; `layout="local"` as they are in a checkout.
    """
    problems = []
    for name in names:
        path = base / name if layout == "repo" else local_path(base, name)
        if not path.is_file():
            problems.append(f"missing {name}")
        elif name == SUMMARY:
            outputs = json.loads(path.read_text(encoding="utf-8"))["outputs"]
            expected = {split: EXPECTED_SHA256[f"{RECORDS}/{split}.jsonl"] for split in SPLITS}
            if {split: outputs[split]["records_sha256"] for split in SPLITS} != expected:
                problems.append(f"{name} describes different records")
        elif sha256_file(path) != EXPECTED_SHA256[name]:
            problems.append(f"{name} does not match {DATA_VERSION}")
    if problems:
        raise RuntimeError(f"{DATA_VERSION} inputs failed verification: {'; '.join(problems)}")


def inputs_revision() -> str:
    """The repo revision to restore from: LLM_LAB_INPUTS_REVISION, else the published one."""
    return settings.optional("LLM_LAB_INPUTS_REVISION", PUBLISHED_REVISION) or PUBLISHED_REVISION


def restore_inputs(
    root: Path,
    repo: str,
    *,
    revision: str,
    token: str | bool | None = None,
    metadata_only: bool = False,
    cache_dir: Path | None = None,
) -> None:
    """Download the inputs at `revision` into the checkout at `root`, after verifying every digest.

    A file that already exists locally must be byte-identical to the verified one; otherwise this raises
    instead of overwriting it. New files are written atomically (staged, then renamed).
    """
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import RevisionNotFoundError

    names = METADATA if metadata_only else (*METADATA, *RECORD_FILES)
    cache = cache_dir if cache_dir is not None else root / "artifacts" / "hf-cache"
    try:
        snapshot = Path(
            snapshot_download(repo, revision=revision, token=token, cache_dir=cache, allow_patterns=list(names))
        )
    except RevisionNotFoundError as e:
        raise SystemExit(
            f"revision {revision} not found in {repo}: publish your inputs with `python -m llm_lab.artifacts upload` "
            "and set LLM_LAB_INPUTS_REVISION to the revision it prints"
        ) from e
    verify_inputs(snapshot, names)
    for name in names:
        source, target = snapshot / name, local_path(root, name)
        if target.exists():
            if not filecmp.cmp(source, target, shallow=False):
                raise RuntimeError(f"local input differs from {repo}@{revision}: {target}")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=target.parent) as temp:
            staged = Path(temp) / target.name
            shutil.copyfile(source, staged)
            staged.replace(target)


def upload_inputs(root: Path, repo: str, *, token: str | None = None) -> str:
    """Verify the local inputs, upload them to `repo` in one commit, and return that commit's revision."""
    from huggingface_hub import CommitOperationAdd, HfApi

    names = (*METADATA, *RECORD_FILES)
    verify_inputs(root, names, layout="local")
    operations = [CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(local_path(root, name))) for name in names]
    commit = HfApi(token=token).create_commit(
        repo, operations, commit_message=f"{DATA_VERSION} experiment inputs (manifests, eval subset, records)"
    )
    return commit.oid


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    restore = sub.add_parser("restore", help="download and verify the inputs into this checkout")
    restore.add_argument("--metadata-only", action="store_true", help="skip the full record files")
    sub.add_parser("upload", help="verify the local inputs and upload them to LLM_LAB_HF_REPO")
    args = parser.parse_args()
    repo = settings.get("LLM_LAB_HF_REPO")
    if args.command == "upload":
        revision = upload_inputs(settings.ROOT, repo)
        print(f"Uploaded verified {DATA_VERSION} inputs. Set LLM_LAB_INPUTS_REVISION={revision}")
    else:
        revision = inputs_revision()
        restore_inputs(settings.ROOT, repo, revision=revision, metadata_only=args.metadata_only)
        print(f"Restored verified {DATA_VERSION} inputs from revision {revision}")


if __name__ == "__main__":
    main()
