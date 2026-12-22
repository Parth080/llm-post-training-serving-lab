"""GPU work on Modal: one app and one volume, in the workspace named by LLM_LAB_MODAL_PROFILE.

    MODAL_PROFILE=<profile> uv run modal run scripts/modal_app.py --job sft-smoke-l4
    MODAL_PROFILE=<profile> uv run modal run --detach scripts/modal_app.py --job <long job>

Personal settings (profile, spend cap, HF repo) come from the gitignored .env; see
src/llm_lab/local_settings.py.

Modal is used for GPU work only. Everything else runs on the laptop.

Laptop side, before anything is sent:
- refuses any Modal profile other than the one in LLM_LAB_MODAL_PROFILE
- refuses a launch that would take the workspace's monthly spend past LLM_LAB_MONTHLY_CAP_USD
- refuses a dirty tree or a HEAD that isn't pushed to GitHub, so every run maps to published code
- ships `git archive HEAD` (never the working tree, never .env) and scans it for credentials

GPU side:
- each function verifies the data digests on the volume and runs one project script
- training checkpoints go to the volume only
- no HF token is present in the containers

Laptop side, after the GPU steps:
- downloads run folders, the final adapter and the latest checkpoint from the volume
- checks them for credentials and uploads them to the HF model repo
- writes a job record with the measured GPU seconds and estimated cost
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import modal

APP_NAME = "llm-post-training-serving-lab"
GPU = "L4"  # 24 GB Ada: bf16, enough for 1.7B LoRA and vLLM; cheapest GPU that does the job
# Upper estimates of GPU-hours per job, including container start and CPU/memory overhead (~15%).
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


def _setting(key: str) -> str:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from llm_lab.local_settings import get

    return get(key)


# Laptop-only settings; the containers never need them.
PROFILE = _setting("LLM_LAB_MODAL_PROFILE") if modal.is_local() else ""


def _usd_per_gpu_hour() -> float:
    return float(_setting("LLM_LAB_USD_PER_GPU_HOUR"))


VOL = "/vol"
RECORDS = f"{VOL}/data/data-v1/records"
ROOT = Path(__file__).resolve().parents[1]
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


def _local_code_snapshot() -> tuple[str, str]:
    """Clean, pushed HEAD -> artifacts/modal/code/<sha>/ (extracted git archive), credential-scanned."""
    if os.environ.get("MODAL_PROFILE") != PROFILE:
        sys.exit(f"refusing to run: set MODAL_PROFILE={PROFILE} (no other Modal profile may be used)")

    def git(*a):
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
    from llm_lab.artifacts import restore_inputs
    from llm_lab.secrets_scan import scan_paths

    restore_inputs(dest, _setting("LLM_LAB_HF_REPO"), metadata_only=True, cache_dir=ROOT / "artifacts" / "hf-cache")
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


def _publish_job(job_id: str) -> None:
    """Laptop only: collect step records (GPU seconds) from the volume, publish outputs, write the job record."""
    sys.path.insert(0, str(ROOT / "src"))
    from huggingface_hub import HfApi

    from llm_lab.publish import hf_repo

    HF_REPO = hf_repo()

    out = ROOT / "artifacts" / "modal" / "jobs" / job_id
    _download(f"/jobs/{job_id}/steps", out / "steps")
    steps = (
        [json.loads(p.read_text()) for p in sorted((out / "steps").glob("*.json"))] if (out / "steps").exists() else []
    )
    record = {
        "job_id": job_id,
        "gpu": GPU,
        "usd_per_gpu_hour": _usd_per_gpu_hour(),
        "steps": steps,
        "gpu_seconds": round(sum(s["seconds"] for s in steps), 1),
        "usd_estimate": round(sum(s["seconds"] for s in steps) / 3600 * _usd_per_gpu_hour(), 3),
        "cost_note": "steps recorded by the GPU functions; a step cancelled mid-run has no record",
    }
    record["published"] = _publish_from_laptop(job_id, trained=_exists(f"/ckpt/{job_id}"))
    out.mkdir(parents=True, exist_ok=True)
    (out / "job.json").write_text(json.dumps(record, indent=2))
    HfApi().upload_file(
        path_or_fileobj=str(out / "job.json"),
        path_in_repo=f"modal-jobs/{job_id}/job.json",
        repo_id=HF_REPO,
        commit_message=f"{job_id}: job record",
    )
    print(json.dumps({k: record[k] for k in ("job_id", "gpu_seconds", "usd_estimate", "published")}, indent=2))


def _workspace_spend_this_month() -> float:
    """Metered cost of the whole workspace this month, from Modal's billing summary (laptop side)."""
    out = subprocess.run(
        ["modal", "billing", "summary", "--for", "this month", "--json"],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "MODAL_PROFILE": PROFILE},
    ).stdout
    return float(json.loads(out)["metered_cost"])


def _check_budget(job: str) -> None:
    """Refuse a launch that would take this month's workspace spend past the cap in .env."""
    if job == "publish":
        return  # laptop only, no GPU
    hours = JOB_ESTIMATE_GPU_HOURS.get(job)
    if hours is None:
        sys.exit(f"refusing to run {job!r}: no GPU-hour estimate on record (add one to JOB_ESTIMATE_GPU_HOURS)")
    estimate = hours * _usd_per_gpu_hour()
    cap = float(_setting("LLM_LAB_MONTHLY_CAP_USD"))
    spent = _workspace_spend_this_month()
    if spent + estimate > cap:
        sys.exit(
            f"refusing to run {job!r}: this month's spend {spent:.2f} + estimate {estimate:.2f} would pass the cap"
        )
    print(f"budget ok for {job}: spent {spent:.2f} + estimate {estimate:.2f} is within the monthly cap")


@app.local_entrypoint()
def main(job: str, run: str = ""):
    _check_budget(job)
    if job == "sft-large":
        job_id = f"sft-large-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{GIT_SHA[:7]}"
        cfg = ["--config", f"{CODE_REMOTE}/configs/sft_large.toml", "--run-name", job_id]
        then = ["--stage", "sft-large", "--mode", "zero", "--adapter", f"{VOL}/ckpt/{job_id}/final-adapter"]
        call = train.spawn(cfg, job_id, then)
        print(json.dumps({"spawned": job, "job_id": job_id, "call_id": call.object_id}))
        return
    if job in (
        "sft-resume",
        "publish",
        "dpo-sample",
        "dpo-smoke",
        "dpo-train",
        "dpo-v2-train",
        "dpo-v2-smoke",
        "grpo-smoke",
        "grpo-train",
        "dpo-large-train",
        "grpo-large-train",
        "grpo-large-false-refusal",
    ):
        if not run:
            sys.exit(f"--run <existing run name> is required for {job}")
        if job == "publish":
            _publish_job(run)
            return
        if job in ("grpo-smoke", "grpo-train", "grpo-large-train", "grpo-large-false-refusal"):
            # --run names the finished SFT run whose adapter is the GRPO parent.
            stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
            stage = {
                "grpo-smoke": "grpo-smoke",
                "grpo-train": "grpo",
                "grpo-large-train": "grpo-large",
                "grpo-large-false-refusal": "grpo-large-false-refusal",
            }[job]
            config = {"grpo-large": "grpo_large", "grpo-large-false-refusal": "grpo_large_false_refusal"}.get(
                stage, "grpo"
            )
            job_name = "grpo-large" if job == "grpo-large-train" else job
            job_id = f"{job_name}-{stamp}-{GIT_SHA[:7]}"
            train_args = [
                "--config",
                f"{CODE_REMOTE}/configs/{config}.toml",
                "--run-name",
                job_id,
                "--sft-adapter",
                f"{VOL}/ckpt/{run}/final-adapter",
            ]
            then = ["--stage", stage, "--mode", "zero", "--adapter", f"{VOL}/ckpt/{job_id}/final-adapter"]
            if job == "grpo-smoke":
                train_args += ["--max-steps", "6"]
                then += ["--per-source", "15"]
            call = train_grpo.spawn(train_args, job_id, then)
            print(json.dumps({"spawned": job, "job_id": job_id, "parent_sft_run": run, "call_id": call.object_id}))
            print(
                f"publish when done: MODAL_PROFILE={PROFILE} uv run modal run scripts/modal_app.py"
                f" --job publish --run {job_id}"
            )
            return
        if job in ("dpo-v2-train", "dpo-v2-smoke", "dpo-large-train"):
            # dpo-large-train: same recipe, parent SFT-large, pairs built from SFT-large's own samples.
            smoke = job == "dpo-v2-smoke"
            config_name, pairs = {
                "dpo-large-train": ("dpo-large", "pairs-large-v1"),
                "dpo-v2-train": ("dpo-v2", "pairs-v2"),
                "dpo-v2-smoke": ("dpo-v2", "pairs-v2-smoke"),
            }[job]
            name = job if smoke else config_name
            stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
            job_id = f"{name}-{stamp}-{GIT_SHA[:7]}"
            pairs_remote = f"{VOL}/data/dpo/{pairs}.jsonl"
            on_volume = _exists("/data/dpo") and any(
                e.path.rsplit("/", 1)[-1] == f"{pairs}.jsonl" for e in volume.listdir("/data/dpo")
            )
            if not on_volume:
                sys.exit(f"refusing to launch {job}: {pairs_remote} is not on the volume yet")
            train_args = [
                "--config",
                f"{CODE_REMOTE}/configs/{config_name.replace('-', '_')}.toml",
                "--run-name",
                job_id,
                "--sft-adapter",
                f"{VOL}/ckpt/{run}/final-adapter",
                "--pairs",
                pairs_remote,
            ]
            then = ["--stage", name, "--mode", "zero", "--adapter", f"{VOL}/ckpt/{job_id}/final-adapter"]
            if smoke:
                then += ["--per-source", "15"]
            call = train_dpo.spawn(train_args, job_id, then)
            print(json.dumps({"spawned": job, "job_id": job_id, "parent_sft_run": run, "call_id": call.object_id}))
            return
        if job in ("dpo-sample", "dpo-smoke", "dpo-train"):
            # --run names the finished SFT run whose adapter is the DPO parent.
            sft_adapter = f"{VOL}/ckpt/{run}/final-adapter"
            stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
            if job == "dpo-sample":
                job_id = f"dpo-sample-{stamp}-{GIT_SHA[:7]}"
                call = sample.spawn(["--config", f"{CODE_REMOTE}/configs/dpo.toml", "--adapter", sft_adapter], job_id)
            else:
                smoke = job == "dpo-smoke"
                job_id = f"{job if smoke else 'dpo'}-{stamp}-{GIT_SHA[:7]}"
                pairs = f"{VOL}/data/dpo/{'pairs-smoke' if smoke else 'pairs'}.jsonl"
                train_args = [
                    "--config",
                    f"{CODE_REMOTE}/configs/dpo.toml",
                    "--run-name",
                    job_id,
                    "--sft-adapter",
                    sft_adapter,
                    "--pairs",
                    pairs,
                ]
                then = [
                    "--stage",
                    "dpo-smoke" if smoke else "dpo",
                    "--mode",
                    "zero",
                    "--adapter",
                    f"{VOL}/ckpt/{job_id}/final-adapter",
                    *(["--per-source", "15"] if smoke else []),
                ]
                call = train_dpo.spawn(train_args, job_id, then)
            print(json.dumps({"spawned": job, "job_id": job_id, "parent_sft_run": run, "call_id": call.object_id}))
            print(
                f"publish when done: MODAL_PROFILE={PROFILE} uv run modal run scripts/modal_app.py"
                f" --job publish --run {job_id}"
            )
            return
        cfg = ["--config", f"{CODE_REMOTE}/configs/sft.toml", "--run-name", run]
        then = ["--stage", "sft", "--mode", "zero", "--adapter", f"{VOL}/ckpt/{run}/final-adapter"]
        call = train.spawn(cfg, run, then)
        print(
            json.dumps(
                {
                    "spawned": "train (resumes from the newest complete checkpoint), then evaluate",
                    "run": run,
                    "call_id": call.object_id,
                }
            )
        )
        print(
            f"publish when done: MODAL_PROFILE={PROFILE} uv run modal run scripts/modal_app.py"
            f" --job publish --run {run}"
        )
        return
    job_id = f"{job}-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{GIT_SHA[:7]}"
    steps = _jobs(job_id).get(job)
    if steps is None:
        sys.exit(f"unknown job {job!r}; choose from {sorted(_jobs('x'))} or sft-resume / publish")
    print(f"job {job_id} on {GPU} (profile {PROFILE}, app {APP_NAME})")
    record = {
        "job_id": job_id,
        "job": job,
        "git_sha": GIT_SHA,
        "gpu": GPU,
        "usd_per_gpu_hour": _usd_per_gpu_hour(),
        "steps": [],
    }
    for fn, args in steps:
        res = fn.remote(args, job_id)
        res["usd_estimate"] = round(res["seconds"] / 3600 * _usd_per_gpu_hour(), 3)
        record["steps"].append(res)
        print(json.dumps(res), flush=True)
        if res["rc"] != 0:
            break
    record["gpu_seconds"] = round(sum(s["seconds"] for s in record["steps"]), 1)
    record["usd_estimate"] = round(sum(s["usd_estimate"] for s in record["steps"]), 3)
    record["cost_note"] = "measured inside the GPU function; container start and image pull add a little"
    # Everything below runs on the laptop: no GPU is held while downloading, scanning or uploading.
    try:
        record["published"] = _publish_from_laptop(
            job_id, trained=any(s["script"] == "train_sft.py" for s in record["steps"])
        )
    except Exception as e:  # noqa: BLE001 - the job record must still be saved
        record["published"] = {"error": f"{type(e).__name__}: {e}"}
    out = ROOT / "artifacts" / "modal" / "jobs" / job_id
    out.mkdir(parents=True, exist_ok=True)
    (out / "job.json").write_text(json.dumps(record, indent=2))
    from huggingface_hub import HfApi

    from llm_lab.publish import hf_repo

    HF_REPO = hf_repo()

    HfApi().upload_file(
        path_or_fileobj=str(out / "job.json"),
        path_in_repo=f"modal-jobs/{job_id}/job.json",
        repo_id=HF_REPO,
        commit_message=f"{job_id}: job record",
    )
    print(json.dumps({k: record[k] for k in ("job_id", "gpu_seconds", "usd_estimate", "published")}, indent=2))
