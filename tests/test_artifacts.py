"""llm_lab.artifacts: inputs are verified against fixed digests before they are used or uploaded."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from llm_lab import artifacts

MANIFEST = f"{artifacts.MANIFESTS}/test.jsonl"
RECORD = f"{artifacts.RECORDS}/test.jsonl"


@pytest.fixture
def tiny_inputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A checkout with one manifest, one record file and a summary, and digests patched to match them."""
    files = {MANIFEST: b'{"id": "a"}\n', RECORD: b'{"id": "a", "text": "x"}\n'}
    for name, data in files.items():
        path = artifacts.local_path(tmp_path, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    record_digest = hashlib.sha256(files[RECORD]).hexdigest()
    monkeypatch.setattr(
        artifacts, "EXPECTED_SHA256", {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    )
    monkeypatch.setattr(artifacts, "SPLITS", ("test",))
    summary = artifacts.local_path(tmp_path, artifacts.SUMMARY)
    summary.write_text(json.dumps({"outputs": {"test": {"records_sha256": record_digest}}, "seconds": 1.0}))
    return tmp_path


def test_records_live_under_artifacts_and_manifests_under_data(tmp_path):
    assert artifacts.local_path(tmp_path, RECORD) == tmp_path / "artifacts" / RECORD
    assert artifacts.local_path(tmp_path, MANIFEST) == tmp_path / MANIFEST


def test_metadata_excludes_files_tracked_in_git():
    # Restoring a git-tracked file would collide with the copy that ships with the code.
    assert not [name for name in artifacts.METADATA if name.startswith(("data/dpo", "data/grpo", "data/bench"))]


def test_verify_accepts_matching_inputs(tiny_inputs):
    artifacts.verify_inputs(tiny_inputs, (MANIFEST, RECORD, artifacts.SUMMARY), layout="local")


def test_verify_rejects_changed_missing_or_mismatched_inputs(tiny_inputs):
    artifacts.local_path(tiny_inputs, MANIFEST).write_text('{"id": "b"}\n')
    artifacts.local_path(tiny_inputs, RECORD).unlink()
    summary = artifacts.local_path(tiny_inputs, artifacts.SUMMARY)
    summary.write_text(json.dumps({"outputs": {"test": {"records_sha256": "0" * 64}}}))
    with pytest.raises(RuntimeError) as err:
        artifacts.verify_inputs(tiny_inputs, (MANIFEST, RECORD, artifacts.SUMMARY), layout="local")
    message = str(err.value)
    assert f"{MANIFEST} does not match" in message
    assert f"missing {RECORD}" in message
    assert "describes different records" in message


def test_upload_verifies_first_and_sends_one_commit(tiny_inputs, monkeypatch):
    sent = {}

    class FakeApi:
        def __init__(self, token=None):
            pass

        def create_commit(self, repo, operations, commit_message):
            sent.update(repo=repo, paths=sorted(op.path_in_repo for op in operations))
            return type("Commit", (), {"oid": "abc123"})()

    monkeypatch.setattr("huggingface_hub.HfApi", FakeApi)
    monkeypatch.setattr(artifacts, "METADATA", (MANIFEST, artifacts.SUMMARY))
    monkeypatch.setattr(artifacts, "RECORD_FILES", (RECORD,))
    assert artifacts.upload_inputs(tiny_inputs, "owner/repo") == "abc123"
    assert sent == {"repo": "owner/repo", "paths": sorted([MANIFEST, artifacts.SUMMARY, RECORD])}

    artifacts.local_path(tiny_inputs, RECORD).write_text("tampered\n")
    sent.clear()
    with pytest.raises(RuntimeError):
        artifacts.upload_inputs(tiny_inputs, "owner/repo")
    assert sent == {}  # nothing is uploaded when verification fails


def test_inputs_revision_defaults_to_the_published_one(monkeypatch):
    monkeypatch.setattr(artifacts.settings, "optional", lambda key, default=None: default)
    assert artifacts.inputs_revision() == artifacts.PUBLISHED_REVISION
    monkeypatch.setattr(artifacts.settings, "optional", lambda key, default=None: "my-revision")
    assert artifacts.inputs_revision() == "my-revision"
