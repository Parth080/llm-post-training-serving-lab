"""Kaggle launcher and runner: one account's credentials only, bounded waits, stop at the first failed command.

Nothing here runs the Kaggle CLI: `run` is replaced by a fake.
"""

from __future__ import annotations

import subprocess

import pytest
from tests.script_loader import ROOT, load_script

from llm_lab import settings

launch = load_script("scripts/kaggle/launch.py", "kaggle_launch")
runner = load_script("scripts/kaggle/runner/runner.py", "kaggle_runner")


@pytest.fixture
def no_dotenv(monkeypatch):
    """Settings come only from the environment set by the test, never from a local .env."""
    monkeypatch.setattr(settings, "_dotenv", lambda path=None: {})


def test_kaggle_env_uses_only_the_configured_account(monkeypatch, tmp_path, no_dotenv):
    ambient = {
        "KAGGLE_KEY": "ambient-key",
        "KAGGLE_API_KEY": "ambient-api-key",
        "KAGGLE_API_KEY_2": "slot-key",
        "KAGGLE_CONFIG_DIR": "/somewhere/.kaggle",
        "KAGGLE_PROXY": "http://proxy",
    }
    for key, value in ambient.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("KAGGLE_USERNAME", "configured-user")
    monkeypatch.setenv("KAGGLE_API_TOKEN", "configured-token")
    monkeypatch.setenv("UNRELATED", "kept")
    read: list[str] = []
    real_optional = settings.optional
    monkeypatch.setattr(settings, "optional", lambda key, default=None: read.append(key) or real_optional(key, default))

    env = launch.kaggle_env(tmp_path)

    assert {k: v for k, v in env.items() if k.startswith("KAGGLE_")} == {
        "KAGGLE_USERNAME": "configured-user",
        "KAGGLE_API_TOKEN": "configured-token",
        "KAGGLE_CONFIG_DIR": str(tmp_path),
    }
    # The CLI also looks for credentials under the home directory; that must be the empty temp dir.
    assert env["HOME"] == env["XDG_CONFIG_HOME"] == str(tmp_path)
    assert env["UNRELATED"] == "kept"
    assert sorted(read) == ["KAGGLE_API_TOKEN", "KAGGLE_USERNAME"]


def test_kaggle_env_fails_clearly_without_settings(monkeypatch, tmp_path, no_dotenv):
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.delenv("KAGGLE_API_TOKEN", raising=False)
    monkeypatch.setenv("KAGGLE_API_KEY", "must-not-be-used")
    with pytest.raises(SystemExit, match="missing setting KAGGLE_USERNAME"):
        launch.kaggle_env(tmp_path)


def test_launcher_has_one_account_and_no_api_key_settings():
    source = (ROOT / "scripts" / "kaggle" / "launch.py").read_text()
    assert "KAGGLE_API_KEY" not in source
    assert "LLM_LAB_KAGGLE_USER" not in source
    assert "--account" not in source


@pytest.mark.parametrize("value", ["owner", "owner/", "/name", "a/b/c"])
def test_token_dataset_must_be_owner_slash_name(value):
    with pytest.raises(SystemExit, match="OWNER/NAME"):
        launch.token_dataset_slug(value)


def test_token_dataset_is_optional():
    assert launch.token_dataset_slug(None) is None
    assert launch.token_dataset_slug("owner/hf-token") == "owner/hf-token"


def fake_run(results: list[tuple[int, str]], calls: list[list[str]]):
    def run(cmd, env=None):
        calls.append(cmd)
        rc, out = results.pop(0) if len(results) > 1 else results[0]
        return subprocess.CompletedProcess(cmd, rc, stdout=out, stderr="")

    return run


def test_dataset_that_never_becomes_ready_stops_the_launch(monkeypatch):
    calls: list[list[str]] = []
    monkeypatch.setattr(launch, "run", fake_run([(0, "pending")], calls))
    with pytest.raises(SystemExit, match="not ready after 30s"):
        launch.wait_for_dataset("owner/llm-lab-bundle", {}, timeout_s=30, poll_s=10, sleep=lambda s: None)
    assert len(calls) == 4


def test_dataset_ready_returns(monkeypatch):
    monkeypatch.setattr(launch, "run", fake_run([(0, "pending"), (0, "ready")], []))
    launch.wait_for_dataset("owner/llm-lab-bundle", {}, timeout_s=30, poll_s=10, sleep=lambda s: None)


def test_kernel_status_that_keeps_failing_stops_the_wait(monkeypatch):
    monkeypatch.setattr(launch, "run", fake_run([(1, "503 Service Unavailable")], []))
    with pytest.raises(SystemExit, match="failed 10 times in a row"):
        launch.wait_for_kernel("owner/llm-lab-runner", {}, timeout_s=10**6, poll_s=1, sleep=lambda s: None)


def test_kernel_that_never_finishes_times_out(monkeypatch):
    monkeypatch.setattr(launch, "run", fake_run([(0, 'has status "RUNNING"')], []))
    with pytest.raises(SystemExit, match="still running"):
        launch.wait_for_kernel("owner/llm-lab-runner", {}, timeout_s=5, poll_s=1, sleep=lambda s: None)


def test_kernel_wait_returns_final_status(monkeypatch):
    results = [(1, "blip"), (0, 'has status "RUNNING"'), (0, 'has status "COMPLETE"')]
    monkeypatch.setattr(launch, "run", fake_run(results, []))
    status = launch.wait_for_kernel("owner/llm-lab-runner", {}, timeout_s=100, poll_s=1, sleep=lambda s: None)
    assert "COMPLETE" in status


def test_runner_stops_at_the_first_failed_command(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "OUT", tmp_path)
    monkeypatch.setattr(runner, "status", {"job_id": "j", "steps": []})
    ran: list[list[str]] = []
    rcs = {"train": 1}
    monkeypatch.setattr(runner, "sh", lambda argv, *a, **k: ran.append(argv) or rcs.get(argv[0], 0))

    runner.run_commands([["prepare"], ["train"], ["resume"], ["evaluate"]], env={})

    assert ran == [["prepare"], ["train"]]
    assert runner.status["result"] == "command_failed"
    assert runner.status["failed_command"] == 1
    assert runner.status["skipped_commands"] == [2, 3]


def test_runner_reports_complete_when_every_command_succeeds(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "OUT", tmp_path)
    monkeypatch.setattr(runner, "status", {"job_id": "j", "steps": []})
    monkeypatch.setattr(runner, "sh", lambda argv, *a, **k: 0)
    runner.run_commands([["a"], ["b"]], env={})
    assert runner.status["result"] == "complete"
    assert [s["rc"] for s in runner.status["steps"]] == [0, 0]
