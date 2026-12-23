"""modal_app laptop-side logic, with the `modal` package replaced by a stub: nothing contacts Modal.

With the stub, `modal.is_local()` is False, so importing the app runs none of the laptop checks (git,
HF, settings) and the decorated GPU functions are inert mocks.
"""

from __future__ import annotations

import json
import sys
from unittest import mock

import pytest
from tests.script_loader import load_script


@pytest.fixture
def app(monkeypatch):
    stub = mock.MagicMock()
    stub.is_local.return_value = False
    monkeypatch.setitem(sys.modules, "modal", stub)
    return load_script("scripts/modal_app.py", "modal_app_under_test")


def record(**overrides) -> dict:
    base = {
        "job_id": "sft-full-x",
        "gpu_seconds": 10.0,
        "usd_estimate": None,
        "steps": [
            {"script": "evaluate.py", "rc": 0, "seconds": 4.0},
            {"script": "train_sft.py", "rc": 0, "seconds": 6.0},
        ],
        "published": {"runs": ["r"]},
    }
    return base | overrides


def test_successful_job_saves_and_uploads_the_record(app, tmp_path):
    uploaded = []
    path = app._save_record_and_exit_on_failure(record(), tmp_path / "job", uploaded.append)
    assert uploaded == [path]
    assert json.loads(path.read_text())["job_id"] == "sft-full-x"


def test_failed_step_exits_nonzero_after_saving(app, tmp_path):
    failed = record(steps=[{"script": "train_sft.py", "rc": 137, "seconds": 6.0}])
    with pytest.raises(SystemExit, match="FAILED: train_sft.py exited with 137"):
        app._save_record_and_exit_on_failure(failed, tmp_path / "job", lambda p: None)
    assert json.loads((tmp_path / "job" / "job.json").read_text())["steps"][0]["rc"] == 137


def test_failed_publish_exits_nonzero_after_saving(app, tmp_path):
    failed = record(published={"error": "HfHubHTTPError: 403"})
    with pytest.raises(SystemExit, match="publish failed: HfHubHTTPError: 403"):
        app._save_record_and_exit_on_failure(failed, tmp_path / "job", lambda p: None)
    assert (tmp_path / "job" / "job.json").exists()


def test_failed_record_upload_exits_nonzero_and_is_kept_locally(app, tmp_path):
    def upload(path):
        raise OSError("network down")

    with pytest.raises(SystemExit, match="job record upload failed: OSError: network down"):
        app._save_record_and_exit_on_failure(record(), tmp_path / "job", upload)
    saved = json.loads((tmp_path / "job" / "job.json").read_text())
    assert saved["record_upload_error"] == "OSError: network down"


def test_publish_errors_are_recorded_not_raised(app, monkeypatch):
    def boom(job_id, trained):
        raise RuntimeError("refusing to upload: credential-like bytes found")

    monkeypatch.setattr(app, "_publish_from_laptop", boom)
    assert app._publish("job", trained=True) == {
        "error": "RuntimeError: refusing to upload: credential-like bytes found"
    }


def test_cost_estimates_only_with_a_price(app):
    assert app._usd(3600, None) is None
    assert app._usd(1800, 2.0) == 1.0


def test_spend_guard_is_off_without_both_settings(app, monkeypatch, capsys):
    monkeypatch.setattr(app, "USD_PER_GPU_HOUR", 1.0)
    monkeypatch.setattr(app, "MONTHLY_CAP_USD", None)
    monkeypatch.setattr(app, "_workspace_spend_this_month", mock.Mock(side_effect=AssertionError("no billing call")))
    app._check_budget("sft-full")
    assert "no spend guard active" in capsys.readouterr().out


def test_spend_guard_refuses_a_launch_past_the_cap(app, monkeypatch):
    monkeypatch.setattr(app, "USD_PER_GPU_HOUR", 1.0)
    monkeypatch.setattr(app, "MONTHLY_CAP_USD", 10.0)
    monkeypatch.setattr(app, "_workspace_spend_this_month", lambda: 9.0)
    with pytest.raises(SystemExit, match="would pass the cap"):
        app._check_budget("sft-full")  # estimate 2.6 GPU-hours
    monkeypatch.setattr(app, "_workspace_spend_this_month", lambda: 1.0)
    app._check_budget("sft-full")


def test_profile_check_is_optional_but_strict_when_set(app, monkeypatch, capsys):
    monkeypatch.setattr(app, "PROFILE", None)
    app._check_profile()
    assert "LLM_LAB_MODAL_PROFILE is not set" in capsys.readouterr().out
    monkeypatch.setattr(app, "PROFILE", "expected")
    monkeypatch.setenv("MODAL_PROFILE", "other")
    with pytest.raises(SystemExit, match="set MODAL_PROFILE=expected"):
        app._check_profile()
    monkeypatch.setenv("MODAL_PROFILE", "expected")
    app._check_profile()


def test_every_job_has_an_estimate(app):
    jobs = set(app._jobs("job-id")) | set(app.SPAWNED_JOBS)
    assert jobs == set(app.JOB_ESTIMATE_GPU_HOURS)


def test_sequential_job_stops_at_the_failed_step_and_exits_nonzero(app, monkeypatch, tmp_path):
    # With the stub every GPU function is the same mock; the first step (train) fails.
    gpu = app.train
    gpu.remote.side_effect = [{"script": "train_sft.py", "rc": 1, "seconds": 5.0}]
    monkeypatch.setattr(app, "ROOT", tmp_path)
    monkeypatch.setattr(app, "GIT_SHA", "abcdef1234")
    monkeypatch.setattr(app, "USD_PER_GPU_HOUR", None)
    published = []
    monkeypatch.setattr(app, "_publish_from_laptop", lambda job_id, trained: published.append(trained) or {})
    monkeypatch.setattr(app, "_upload_job_record", lambda job_id: lambda path: None)

    with pytest.raises(SystemExit, match="FAILED: train_sft.py exited with 1"):
        app._run_sequential("sft-rank8")

    assert gpu.remote.call_count == 1  # the evaluation after the failed training never ran
    assert published == [True]  # the failed run's outputs are still published for inspection
    (job_json,) = (tmp_path / "artifacts" / "modal" / "jobs").glob("sft-rank8-*/job.json")
    saved = json.loads(job_json.read_text())
    assert saved["gpu_seconds"] == 5.0 and saved["usd_estimate"] is None
