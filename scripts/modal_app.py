"""GPU work on Modal: one app and one volume. Training and offline evaluation run here; everything else
runs on the laptop.

    uv run modal run scripts/modal_app.py --job sft-smoke-l4
    uv run modal run --detach scripts/modal_app.py --job <job> [--run <run name>]
    uv run modal run scripts/modal_app.py --job publish --run <job id>

Jobs:
  sft-smoke-l4, sft-full, sft-rank8   run their GPU steps in order from this process, then publish
  sft-large                           spawn training (then evaluation) and return; publish later
  sft-resume --run RUN                resume an SFT (16k, configs/sft.toml) run from its newest checkpoint
                                      on the volume, then evaluate
  dpo-sample|dpo-smoke|dpo-train --run SFT_RUN
  dpo-v2-smoke|dpo-v2-train|dpo-large-train --run SFT_RUN
  grpo-smoke|grpo-train|grpo-large-train|grpo-large-false-refusal --run SFT_RUN
                                      spawn training on top of SFT_RUN's adapter (then evaluation)
  publish --run JOB_ID                download a finished job's outputs from the volume and publish them
Spawned jobs keep running after this process exits; publish them when they finish. Any failed step or
failed publish exits nonzero, after the job record is saved.

Settings (environment or the gitignored .env, see .env.example; all optional except LLM_LAB_HF_REPO):
  LLM_LAB_HF_REPO           HF model repo that outputs are published to
  LLM_LAB_MODAL_PROFILE     if set, refuse to run unless MODAL_PROFILE names this profile
  LLM_LAB_USD_PER_GPU_HOUR  GPU price; enables cost estimates in job records
  LLM_LAB_MONTHLY_CAP_USD   with the price, refuse a launch that would take this month's metered
                            workspace spend (`modal billing summary`) past the cap

Laptop side, before anything is sent:
- refuses a dirty tree or a HEAD that isn't pushed, so every run maps to published code
- ships `git archive HEAD` (never the working tree, never .env) and scans it for credentials
GPU side:
- each function verifies the data digests on the volume and runs one project script
- training checkpoints go to the volume only; no HF token is present in the containers
Laptop side, after the GPU steps:
- downloads run folders, the final adapter and the latest checkpoint from the volume
- checks them for credentials and uploads them to the HF model repo
- writes a job record with the measured GPU seconds (and the estimated cost when a price is set)
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tarfile
import time
from collections.abc import Callable
from pathlib import Path

import modal

APP_NAME = "llm-post-training-serving-lab"
GPU = "L4"  # 24 GB Ada: bf16, enough for 1.7B LoRA and vLLM; the smallest GPU that does the job
# Upper estimates of GPU-hours per job, including container start and CPU/memory overhead (~15%).
# Used by the spend guard; a GPU job without an estimate is refused while the guard is active.
JOB_ESTIMATE_GPU_HOURS = {
    "sft-smoke-l4": 0.4,
    "sft-full": 2.6,
    "sft-rank8": 2.6,
    "sft-resume": 1.1,
    "sft-large": 2.8,
    "dpo-sample": 0.3,
    "dpo-smoke": 0.2,
    "dpo-train": 0.7,
    "dpo-v2-train": 0.7,
    "dpo-v2-smoke": 0.2,
    "grpo-smoke": 0.25,
    "grpo-train": 1.8,
    "dpo-large-train": 0.7,
    "grpo-large-train": 1.8,
    "grpo-large-false-refusal": 1.8,
}
ROOT = Path(__file__).resolve().parents[1]


def _optional_setting(key: str) -> str | None:
    sys.path.insert(0, str(ROOT / "src"))
    from llm_lab.settings import optional

    return optional(key)


def _required_setting(key: str) -> str:
    sys.path.insert(0, str(ROOT / "src"))
    from llm_lab.settings import get

    return get(key)


def _float_setting(key: str) -> float | None:
    value = _optional_setting(key)
    if value is None:
        return None
    try:
        return float(value)
    except ValueError:
        sys.exit(f"setting {key} must be a number, got {value!r}")


# Laptop-only settings; the containers never read them.
if modal.is_local():
    PROFILE = _optional_setting("LLM_LAB_MODAL_PROFILE")
    USD_PER_GPU_HOUR = _float_setting("LLM_LAB_USD_PER_GPU_HOUR")
    MONTHLY_CAP_USD = _float_setting("LLM_LAB_MONTHLY_CAP_USD")
else:
    PROFILE, USD_PER_GPU_HOUR, MONTHLY_CAP_USD = None, None, None


def _usd(seconds: float, rate: float | None) -> float | None:
    """Estimated cost of `seconds` of GPU time, or None when no price is configured."""
    return None if rate is None else round(seconds / 3600 * rate, 3)


VOL = "/vol"
RECORDS = f"{VOL}/data/data-v1/records"
CODE_REMOTE = "/code"

TRAIN_PINS = [
    "torch==2.14.0",
    "transformers==5.25.1",
    "peft==0.22.0",
    "trl==1.20.0",
    "bitsandbytes==0.51.0",
    "accelerate==1.16.0",
    "datasets==5.2.0",
    "huggingface-hub==2.8.0",
    "pyarrow==26.0.1",
    "pydantic==2.14.4",
    "jinja2==3.1.6",
]
VLLM_PINS = ["vllm==0.35.0", "pydantic==2.14.4"]


def _check_profile() -> None:
    """With LLM_LAB_MODAL_PROFILE set, refuse to run under any other Modal profile."""
    if PROFILE is None:
        print("note: LLM_LAB_MODAL_PROFILE is not set; using the active Modal profile")
    elif os.environ.get("MODAL_PROFILE") != PROFILE:
        sys.exit(f"refusing to run: set MODAL_PROFILE={PROFILE} (LLM_LAB_MODAL_PROFILE allows no other profile)")


def _local_code_snapshot() -> tuple[str, str]:
    """Clean, pushed HEAD -> artifacts/modal/code/<sha>/ (extracted git archive), credential-scanned."""
    _check_profile()

    def git(*a: str) -> str:
        return subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True, check=True).stdout.strip()

    if git("status", "--porcelain"):
        sys.exit("refusing to run: uncommitted changes (commit and push first)")
    sha = git("rev-parse", "HEAD")
    git("fetch", "-q", "origin")
    if not git("branch", "-r", "--contains", sha):
        sys.exit("refusing to run: HEAD is not pushed to GitHub")
    dest = ROOT / "artifacts" / "modal" / "code" / sha
    if not dest.exists():
        dest.mkdir(parents=True)
        archive = dest.with_suffix(".tar.gz")
        subprocess.run(["git", "-C", str(ROOT), "archive", "--format=tar.gz", "-o", str(archive), sha], check=True)
        with tarfile.open(archive) as tf:
            tf.extractall(dest, filter="data")
        archive.unlink()
        (dest / "GIT_SHA").write_text(sha)
    sys.path.insert(0, str(ROOT / "src"))
    from llm_lab.artifacts import inputs_revision, restore_inputs
    from llm_lab.secrets_scan import scan_paths

    restore_inputs(
        dest,
        _required_setting("LLM_LAB_HF_REPO"),
        revision=inputs_revision(),
        metadata_only=True,
        cache_dir=ROOT / "artifacts" / "hf-cache",
    )
    findings = scan_paths([p for p in dest.rglob("*") if p.is_file()], dest)
    if findings:
        sys.exit(f"refusing to ship code with possible credentials: {findings}")
    return str(dest), sha


# Locally: enforce the profile and snapshot the pushed code. In the container the code is already mounted.
CODE_LOCAL, GIT_SHA = _local_code_snapshot() if modal.is_local() else ("/nonexistent", "")

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(APP_NAME, create_if_missing=False)
ENV = {
    "HF_HOME": f"{VOL}/hf-home",
    "PYTHONUNBUFFERED": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "LLM_LAB_CKPT_DIR": f"{VOL}/ckpt",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    # The FlashInfer sampler JIT-compiles kernels and the slim image has no CUDA compiler; greedy
    # decoding does not need it.
    "VLLM_USE_FLASHINFER_SAMPLER": "0",
}
train_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(*TRAIN_PINS)
    .env(ENV)
    .add_local_dir(CODE_LOCAL, CODE_REMOTE)
)
vllm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(*VLLM_PINS)
    .env(ENV)
    .add_local_dir(CODE_LOCAL, CODE_REMOTE)
)


def _verify_records() -> None:
    import hashlib

    summary = json.loads(Path(f"{CODE_REMOTE}/data/manifests/data-v1/summary.json").read_text())
    for split, info in summary["outputs"].items():
        digest = hashlib.sha256(Path(f"{RECORDS}/{split}.jsonl").read_bytes()).hexdigest()
        if digest != info["records_sha256"]:
            raise RuntimeError(f"{split} records on the volume do not match the data-v1 manifest")


def _run_script(script: str, args: list[str], job_id: str) -> dict:
    """GPU-side only: run one project script against the volume. No uploads here (the laptop publishes)."""
    t0 = time.time()
    volume.reload()
    _verify_records()
    out = Path(f"{VOL}/runs/{job_id}")
    out.mkdir(parents=True, exist_ok=True)
    no_hub = ["--no-hub"] if script in ("train_sft.py", "train_dpo.py", "train_grpo.py") else []
    cmd = [
        sys.executable,
        f"{CODE_REMOTE}/scripts/{script}",
        *args,
        *no_hub,
        "--records-dir",
        RECORDS,
        "--out-dir",
        str(out),
    ]
    print("$", " ".join(cmd), flush=True)
    rc = subprocess.run(cmd).returncode
    volume.commit()
    return {"script": script, "rc": rc, "seconds": round(time.time() - t0, 1)}


fn_kwargs = dict(gpu=GPU, volumes={VOL: volume}, max_containers=1, retries=0)


def _record_step(job_id: str, res: dict) -> None:
    """Persist each GPU step's outcome and seconds on the volume, so cost is known even if no client is listening."""
    d = Path(f"{VOL}/jobs/{job_id}/steps")
    d.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    (d / f"{stamp}-{res['script']}.json").write_text(json.dumps({**res, "finished_utc": stamp}))
    volume.commit()


@app.function(image=train_image, timeout=6 * 3600, **fn_kwargs)
def train(args: list[str], job_id: str, then_evaluate: list[str] | None = None) -> dict:
    """Train; on success optionally spawn the evaluation itself (no laptop needed in between)."""
    res = _run_script("train_sft.py", args, job_id)
    _record_step(job_id, res)
    if res["rc"] == 0 and then_evaluate:
        res["spawned_evaluation"] = evaluate.spawn(then_evaluate, job_id).object_id
    return res


@app.function(image=vllm_image, timeout=2 * 3600, **fn_kwargs)
def evaluate(args: list[str], job_id: str) -> dict:
    res = _run_script("evaluate.py", args, job_id)
    _record_step(job_id, res)
    return res


@app.function(image=vllm_image, timeout=2 * 3600, **fn_kwargs)
def sample(args: list[str], job_id: str) -> dict:
    res = _run_script("sample_policy.py", args, job_id)
    _record_step(job_id, res)
    return res


@app.function(image=train_image, timeout=8 * 3600, **fn_kwargs)
def train_grpo(args: list[str], job_id: str, then_evaluate: list[str] | None = None) -> dict:
    res = _run_script("train_grpo.py", args, job_id)
    _record_step(job_id, res)
    if res["rc"] == 0 and then_evaluate:
        res["spawned_evaluation"] = evaluate.spawn(then_evaluate, job_id).object_id
    return res


@app.function(image=train_image, timeout=6 * 3600, **fn_kwargs)
def train_dpo(args: list[str], job_id: str, then_evaluate: list[str] | None = None) -> dict:
    res = _run_script("train_dpo.py", args, job_id)
    _record_step(job_id, res)
    if res["rc"] == 0 and then_evaluate:
        res["spawned_evaluation"] = evaluate.spawn(then_evaluate, job_id).object_id
    return res


# ---------------------------------------------------------------- laptop-side publishing


def _exists(remote: str) -> bool:
    try:
        volume.listdir(remote)
        return True
    except modal.exception.NotFoundError:
        return False


def _download(remote: str, local: Path) -> int:
    """Copy a volume folder to the laptop. Returns the number of files (0 if the folder doesn't exist)."""
    if not _exists(remote):
        return 0
    n = 0
    for entry in volume.iterdir(remote, recursive=True):
        if entry.type.name != "FILE":
            continue
        dest = local / Path(entry.path).relative_to(remote.lstrip("/"))
        dest.parent.mkdir(parents=True, exist_ok=True)
        with open(dest, "wb") as f:
            for chunk in volume.read_file(entry.path):
                f.write(chunk)
        n += 1
    return n


def _publish_from_laptop(job_id: str, trained: bool) -> dict:
    """Download the job's outputs from the volume, check them for credentials, upload to HF (all on the laptop)."""
    sys.path.insert(0, str(ROOT / "src"))
    from huggingface_hub import HfApi

    from llm_lab.publish import assert_no_credentials, hf_repo, publish_folder

    HF_REPO = hf_repo()

    local = ROOT / "artifacts" / "modal" / "jobs" / job_id
    done: dict = {"runs": [], "adapter": None, "checkpoint": None, "redacted": []}
    _download(f"/runs/{job_id}", local / "runs")
    run_dirs = sorted(p for p in (local / "runs").iterdir() if p.is_dir()) if (local / "runs").exists() else []
    for run_dir in run_dirs:
        done["redacted"] += publish_folder(run_dir, f"runs/{run_dir.name}", f"{job_id}: {run_dir.name}")
        done["runs"].append(run_dir.name)
    if trained and _exists(f"/ckpt/{job_id}"):
        api = HfApi()
        ckpts = sorted(
            (e.path for e in volume.listdir(f"/ckpt/{job_id}") if "/checkpoint-" in e.path),
            key=lambda x: int(x.rsplit("-", 1)[1]),
        )
        for remote, kind in [
            (f"/ckpt/{job_id}/final-adapter", "adapters"),
            *([(ckpts[-1], "checkpoints")] if ckpts else []),
        ]:
            dest = local / kind / Path(remote).name
            if _download(remote, dest) == 0:
                continue
            assert_no_credentials(dest)
            target = f"adapters/{job_id}" if kind == "adapters" else f"checkpoints/{job_id}/{Path(remote).name}"
            api.upload_folder(
                repo_id=HF_REPO, folder_path=str(dest), path_in_repo=target, commit_message=f"{job_id}: {kind}"
            )
            done["adapter" if kind == "adapters" else "checkpoint"] = target
    return done


# ---------------------------------------------------------------- jobs


def _jobs(job_id: str) -> dict[str, list[tuple]]:
    smoke_cfg = ["--config", f"{CODE_REMOTE}/configs/sft_smoke_l4.toml", "--run-name", job_id]
    full_cfg = ["--config", f"{CODE_REMOTE}/configs/sft.toml", "--run-name", job_id]
    return {
        "sft-rank8": [
            (train, ["--config", f"{CODE_REMOTE}/configs/sft_rank8.toml", "--run-name", job_id]),
            (evaluate, ["--stage", "sft-rank8", "--mode", "zero", "--adapter", f"{VOL}/ckpt/{job_id}/final-adapter"]),
        ],
        # Base model re-scored on the L4 (so all checkpoints share hardware), then full SFT
        # (16k examples, ~1.9 h), then the SFT adapter scored on the full eval set.
        "sft-full": [
            (evaluate, ["--stage", "base", "--mode", "zero"]),
            (evaluate, ["--stage", "base", "--mode", "few"]),
            (train, full_cfg),
            (evaluate, ["--stage", "sft", "--mode", "zero", "--adapter", f"{VOL}/ckpt/{job_id}/final-adapter"]),
        ],
        # Train 3 steps and stop; a new container resumes from the checkpoint on the volume and
        # finishes; then vLLM loads the adapter and evaluates 15 items per source.
        "sft-smoke-l4": [
            (train, [*smoke_cfg, "--stop-after-steps", "3"]),
            (train, smoke_cfg),
            (
                evaluate,
                [
                    "--stage",
                    "sft-smoke-l4",
                    "--mode",
                    "zero",
                    "--per-source",
                    "15",
                    "--adapter",
                    f"{VOL}/ckpt/{job_id}/final-adapter",
                ],
            ),
        ],
    }


def _job_failures(record: dict) -> list[str]:
    """Everything that went wrong in a job record: failed GPU steps, a failed publish, a failed record upload."""
    failures = [f"{s['script']} exited with {s['rc']}" for s in record.get("steps", []) if s.get("rc") != 0]
    published = record.get("published")
    if isinstance(published, dict) and published.get("error"):
        failures.append(f"publish failed: {published['error']}")
    if record.get("record_upload_error"):
        failures.append(f"job record upload failed: {record['record_upload_error']}")
    return failures


def _save_record_and_exit_on_failure(record: dict, out: Path, upload: Callable[[Path], None]) -> Path:
    """Write job.json locally, upload it, then stop with a nonzero exit if anything in the job failed.

    The record is always saved first, so a failed job still leaves its measured GPU seconds behind."""
    out.mkdir(parents=True, exist_ok=True)
    path = out / "job.json"
    path.write_text(json.dumps(record, indent=2))
    try:
        upload(path)
    except Exception as e:  # noqa: BLE001 - reported below and in the local record
        record["record_upload_error"] = f"{type(e).__name__}: {e}"
        path.write_text(json.dumps(record, indent=2))
    summary = ("job_id", "gpu_seconds", "usd_estimate", "published")
    print(json.dumps({k: record.get(k) for k in summary}, indent=2))
    if failures := _job_failures(record):
        raise SystemExit(f"job {record['job_id']} FAILED: " + "; ".join(failures) + f" (record: {path})")
    return path


def _upload_job_record(job_id: str) -> Callable[[Path], None]:
    def upload(path: Path) -> None:
        sys.path.insert(0, str(ROOT / "src"))
        from huggingface_hub import HfApi

        from llm_lab.publish import hf_repo

        HfApi().upload_file(
            path_or_fileobj=str(path),
            path_in_repo=f"modal-jobs/{job_id}/job.json",
            repo_id=hf_repo(),
            commit_message=f"{job_id}: job record",
        )

    return upload


def _publish(job_id: str, trained: bool) -> dict:
    """Publish from the laptop; an exception is recorded instead of raised so the job record is still saved."""
    try:
        return _publish_from_laptop(job_id, trained=trained)
    except Exception as e:  # noqa: BLE001 - recorded, then turned into a nonzero exit
        return {"error": f"{type(e).__name__}: {e}"}


def _publish_job(job_id: str) -> None:
    """Laptop only: collect step records (GPU seconds) from the volume, publish outputs, write the job record."""
    out = ROOT / "artifacts" / "modal" / "jobs" / job_id
    _download(f"/jobs/{job_id}/steps", out / "steps")
    steps = [json.loads(p.read_text()) for p in sorted((out / "steps").glob("*.json"))]
    if not steps:
        sys.exit(f"no step records for {job_id} on the volume (wrong job id, or the job has not finished a step)")
    seconds = sum(s["seconds"] for s in steps)
    record = {
        "job_id": job_id,
        "gpu": GPU,
        "usd_per_gpu_hour": USD_PER_GPU_HOUR,
        "steps": steps,
        "gpu_seconds": round(seconds, 1),
        "usd_estimate": _usd(seconds, USD_PER_GPU_HOUR),
        "cost_note": "steps recorded by the GPU functions; a step cancelled mid-run has no record",
        "published": _publish(job_id, trained=_exists(f"/ckpt/{job_id}")),
    }
    _save_record_and_exit_on_failure(record, out, _upload_job_record(job_id))


def _workspace_spend_this_month() -> float:
    """Metered cost of the whole workspace this month, from Modal's billing summary (laptop side)."""
    env = {**os.environ, **({"MODAL_PROFILE": PROFILE} if PROFILE else {})}
    out = subprocess.run(
        ["modal", "billing", "summary", "--for", "this month", "--json"],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    ).stdout
    return float(json.loads(out)["metered_cost"])


def _check_budget(job: str) -> None:
    """Spend guard: refuse a launch whose estimate would take this month's workspace spend past the cap.

    Active only when both LLM_LAB_MONTHLY_CAP_USD and LLM_LAB_USD_PER_GPU_HOUR are set."""
    if USD_PER_GPU_HOUR is None or MONTHLY_CAP_USD is None:
        print("note: no spend guard active (set LLM_LAB_MONTHLY_CAP_USD and LLM_LAB_USD_PER_GPU_HOUR to enable it)")
        return
    hours = JOB_ESTIMATE_GPU_HOURS.get(job)
    if hours is None:
        sys.exit(f"refusing to run {job!r}: no GPU-hour estimate on record (add one to JOB_ESTIMATE_GPU_HOURS)")
    estimate = hours * USD_PER_GPU_HOUR
    spent = _workspace_spend_this_month()
    if spent + estimate > MONTHLY_CAP_USD:
        sys.exit(
            f"refusing to run {job!r}: this month's spend {spent:.2f} + estimate {estimate:.2f} would pass the cap"
        )
    print(f"budget ok for {job}: spent {spent:.2f} + estimate {estimate:.2f} is within the monthly cap")


# ---------------------------------------------------------------- launching


def _new_job_id(name: str) -> str:
    return f"{name}-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{GIT_SHA[:7]}"


def _adapter(run: str) -> str:
    """Path on the volume of a finished training run's final adapter."""
    return f"{VOL}/ckpt/{run}/final-adapter"


def _announce(info: dict, publish_id: str) -> None:
    print(json.dumps(info))
    profile = f"MODAL_PROFILE={PROFILE} " if PROFILE else ""
    print(f"publish when done: {profile}uv run modal run scripts/modal_app.py --job publish --run {publish_id}")


def _spawn_sft_large(job: str, run: str) -> None:
    job_id = _new_job_id("sft-large")
    cfg = ["--config", f"{CODE_REMOTE}/configs/sft_large.toml", "--run-name", job_id]
    then = ["--stage", "sft-large", "--mode", "zero", "--adapter", _adapter(job_id)]
    call = train.spawn(cfg, job_id, then)
    _announce({"spawned": job, "job_id": job_id, "call_id": call.object_id}, job_id)


def _spawn_sft_resume(job: str, run: str) -> None:
    """Resume an SFT (16k) `run` from its newest complete checkpoint on the volume, then evaluate it.

    The run identity includes the config digest, so a run trained from another config refuses to resume here.
    """
    cfg = ["--config", f"{CODE_REMOTE}/configs/sft.toml", "--run-name", run]
    then = ["--stage", "sft", "--mode", "zero", "--adapter", _adapter(run)]
    call = train.spawn(cfg, run, then)
    _announce({"spawned": "train (resume), then evaluate", "run": run, "call_id": call.object_id}, run)


# job -> (eval stage and job-id prefix, config name). --run names the SFT run whose adapter is the parent.
GRPO_JOBS = {
    "grpo-smoke": ("grpo-smoke", "grpo"),
    "grpo-train": ("grpo", "grpo"),
    "grpo-large-train": ("grpo-large", "grpo_large"),
    "grpo-large-false-refusal": ("grpo-large-false-refusal", "grpo_large_false_refusal"),
}
GRPO_SMOKE_STEPS = 6
SMOKE_EVAL_PER_SOURCE = ["--per-source", "15"]


def _spawn_grpo(job: str, run: str) -> None:
    stage, config = GRPO_JOBS[job]
    job_id = _new_job_id("grpo-large" if job == "grpo-large-train" else job)
    train_args = [
        *("--config", f"{CODE_REMOTE}/configs/{config}.toml", "--run-name", job_id),
        *("--sft-adapter", _adapter(run)),
    ]
    then = ["--stage", stage, "--mode", "zero", "--adapter", _adapter(job_id)]
    if job == "grpo-smoke":
        train_args += ["--max-steps", str(GRPO_SMOKE_STEPS)]
        then += SMOKE_EVAL_PER_SOURCE
    call = train_grpo.spawn(train_args, job_id, then)
    _announce({"spawned": job, "job_id": job_id, "parent_sft_run": run, "call_id": call.object_id}, job_id)


# job -> (stage / config name, preference-pairs file on the volume). dpo-large-train: same recipe as
# dpo-v2, parent SFT-large, pairs built from SFT-large's own samples.
DPO_V2_JOBS = {
    "dpo-v2-train": ("dpo-v2", "pairs-v2"),
    "dpo-v2-smoke": ("dpo-v2", "pairs-v2-smoke"),
    "dpo-large-train": ("dpo-large", "pairs-large-v1"),
}


def _spawn_dpo_v2(job: str, run: str) -> None:
    config_name, pairs = DPO_V2_JOBS[job]
    smoke = job == "dpo-v2-smoke"
    name = job if smoke else config_name
    job_id = _new_job_id(name)
    on_volume = _exists("/data/dpo") and any(
        e.path.rsplit("/", 1)[-1] == f"{pairs}.jsonl" for e in volume.listdir("/data/dpo")
    )
    pairs_remote = f"{VOL}/data/dpo/{pairs}.jsonl"
    if not on_volume:
        sys.exit(f"refusing to launch {job}: {pairs_remote} is not on the volume yet")
    train_args = [
        *("--config", f"{CODE_REMOTE}/configs/{config_name.replace('-', '_')}.toml", "--run-name", job_id),
        *("--sft-adapter", _adapter(run), "--pairs", pairs_remote),
    ]
    then = ["--stage", name, "--mode", "zero", "--adapter", _adapter(job_id)]
    if smoke:
        then += SMOKE_EVAL_PER_SOURCE
    call = train_dpo.spawn(train_args, job_id, then)
    _announce({"spawned": job, "job_id": job_id, "parent_sft_run": run, "call_id": call.object_id}, job_id)


def _spawn_dpo_v1(job: str, run: str) -> None:
    """The first DPO recipe: sample from the SFT policy (dpo-sample), then train on the built pairs."""
    if job == "dpo-sample":
        job_id = _new_job_id("dpo-sample")
        call = sample.spawn(["--config", f"{CODE_REMOTE}/configs/dpo.toml", "--adapter", _adapter(run)], job_id)
    else:
        smoke = job == "dpo-smoke"
        job_id = _new_job_id(job if smoke else "dpo")
        pairs = f"{VOL}/data/dpo/{'pairs-smoke' if smoke else 'pairs'}.jsonl"
        train_args = [
            *("--config", f"{CODE_REMOTE}/configs/dpo.toml", "--run-name", job_id),
            *("--sft-adapter", _adapter(run), "--pairs", pairs),
        ]
        then = [
            *("--stage", "dpo-smoke" if smoke else "dpo", "--mode", "zero", "--adapter", _adapter(job_id)),
            *(SMOKE_EVAL_PER_SOURCE if smoke else []),
        ]
        call = train_dpo.spawn(train_args, job_id, then)
    _announce({"spawned": job, "job_id": job_id, "parent_sft_run": run, "call_id": call.object_id}, job_id)


# Jobs that spawn detached GPU work and return. All but sft-large need --run.
SPAWNED_JOBS: dict[str, Callable[[str, str], None]] = {
    "sft-large": _spawn_sft_large,
    "sft-resume": _spawn_sft_resume,
    **dict.fromkeys(GRPO_JOBS, _spawn_grpo),
    **dict.fromkeys(DPO_V2_JOBS, _spawn_dpo_v2),
    **dict.fromkeys(("dpo-sample", "dpo-smoke", "dpo-train"), _spawn_dpo_v1),
}


def _run_sequential(job: str) -> None:
    """Run the job's GPU steps in order from this process, stop at the first failure, then publish."""
    job_id = _new_job_id(job)
    steps = _jobs(job_id)[job]
    print(f"job {job_id} on {GPU} (profile {PROFILE or 'active'}, app {APP_NAME})")
    record: dict = {
        "job_id": job_id,
        "job": job,
        "git_sha": GIT_SHA,
        "gpu": GPU,
        "usd_per_gpu_hour": USD_PER_GPU_HOUR,
        "steps": [],
    }
    for fn, args in steps:
        res = fn.remote(args, job_id)
        res["usd_estimate"] = _usd(res["seconds"], USD_PER_GPU_HOUR)
        record["steps"].append(res)
        print(json.dumps(res), flush=True)
        if res["rc"] != 0:
            print(f"step {res['script']} failed with exit code {res['rc']}; skipping the remaining steps", flush=True)
            break
    seconds = sum(s["seconds"] for s in record["steps"])
    record["gpu_seconds"] = round(seconds, 1)
    record["usd_estimate"] = _usd(seconds, USD_PER_GPU_HOUR)
    record["cost_note"] = "measured inside the GPU function; container start and image pull add a little"
    # Everything below runs on the laptop: no GPU is held while downloading, scanning or uploading.
    # Outputs of a failed step are published too, so the failure can be inspected.
    trained = any(s["script"] == "train_sft.py" for s in record["steps"])
    record["published"] = _publish(job_id, trained=trained)
    _save_record_and_exit_on_failure(record, ROOT / "artifacts" / "modal" / "jobs" / job_id, _upload_job_record(job_id))


@app.local_entrypoint()
def main(job: str, run: str = "") -> None:
    sequential = set(_jobs("job-id"))
    if job == "publish":
        if not run:
            sys.exit("--run <job id> is required for publish")
        _publish_job(run)
        return
    if job not in sequential | SPAWNED_JOBS.keys():
        sys.exit(f"unknown job {job!r}; choose from {sorted(sequential | SPAWNED_JOBS.keys() | {'publish'})}")
    if job in SPAWNED_JOBS and job != "sft-large" and not run:
        sys.exit(f"--run <existing run name> is required for {job}")
    _check_budget(job)
    if job in sequential:
        _run_sequential(job)
    else:
        SPAWNED_JOBS[job](job, run)
