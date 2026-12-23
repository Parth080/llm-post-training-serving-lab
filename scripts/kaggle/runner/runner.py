"""Kaggle job runner: one notebook for every GPU job, so the HF secret is attached once.

Not run by hand: scripts/kaggle/launch.py uploads a private Kaggle dataset `llm-lab-bundle` holding the
committed code (code.bundle, a .tar.gz) and job.json, writes JOB_ID below and pushes this notebook.
The runner then:
  1. checks that the bundle carries this JOB_ID (never runs a stale bundle),
  2. gets the HF token: the Kaggle Secret HF_API_TOKEN, else the optional private token dataset named
     in job.json (see _token_from_dataset),
  3. downloads the data records from the HF model repo and verifies their sha256,
  4. installs each pinned engine into its own venv, plus the project code,
  5. runs the job's commands in order, logging each, and stops at the first one that fails,
  6. redacts the token and anything credential-like, then uploads only runs/ and logs/ to the HF
     repo under runs/ and kaggle-logs/,
  7. writes job_status.json (result: complete, command_failed or error), which the launcher checks.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tarfile
import time
import traceback
from pathlib import Path

JOB_ID = "__JOB_ID__"  # replaced by the launcher
WORK = Path("/tmp/llm-lab")
OUT = Path("/kaggle/working")
CODE = WORK / "code"
UV_VERSION = "0.14.0"
# One venv per role, each with its own pinned stack. The project code goes into the vllm venv
# without deps (so vLLM's pins stay untouched) and into the train venv with its deps.
ENVS = {
    "vllm": {"pins": ["vllm==0.35.0"], "code_deps": False},
    "sglang": {"pins": ["sglang==1.0.0"], "code_deps": False},
    "train": {
        "pins": [
            "torch==2.14.0",
            "transformers==5.25.1",
            "peft==0.22.0",
            "trl==1.20.0",
            "bitsandbytes==0.51.0",
            "accelerate==1.16.0",
            "datasets==5.2.0",
        ],
        "code_deps": True,
    },
}
T0 = time.time()
status: dict = {"job_id": JOB_ID, "steps": []}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def step(name: str, **info: object) -> None:
    """Record a finished step in job_status.json (rewritten after every step, so a crash keeps progress)."""
    status["steps"].append({"step": name, "t": round(time.time() - T0, 1), **info})
    (OUT / "job_status.json").write_text(json.dumps(status, indent=2))
    log(f"{name} {info if info else ''}")


def sh(cmd: list[str], log_name: str | None = None, env: dict | None = None, check: bool = True) -> int:
    """Run `cmd`, streaming its output to the notebook log and to logs/<log_name>."""
    log("$ " + " ".join(cmd))
    with open(OUT / "logs" / log_name, "a") if log_name else open(os.devnull, "w") as lf:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        for line in p.stdout:
            sys.stdout.write(line)
            lf.write(line)
        rc = p.wait()
    if check and rc != 0:
        raise RuntimeError(f"command failed ({rc}): {' '.join(cmd[:4])}")
    return rc


def find_bundle() -> Path:
    for job in Path("/kaggle/input").rglob("job.json"):
        if json.loads(job.read_text()).get("job_id") == JOB_ID:
            return job.parent
    raise RuntimeError(f"no bundle with job_id {JOB_ID} under /kaggle/input (dataset version not ready?)")


def _token_from_dataset(slug: str) -> str | None:
    """Optional fallback: the HF token from a private Kaggle dataset attached to this notebook.

    `slug` is the dataset's name (job.json `token_dataset_slug`, from LLM_LAB_KAGGLE_TOKEN_DATASET). The
    dataset holds a `*.env` file with a line such as `HF_TOKEN=hf_...`; the first non-empty value whose key
    contains both "HF" and "TOKEN" is used (an `export ` prefix and quotes are allowed). Never logged.
    """
    if not slug:
        return None
    for path in sorted(Path("/kaggle/input").rglob("*.env")):
        if slug not in str(path):  # only files from the named dataset
            continue
        for line in path.read_text().splitlines():
            key, sep, value = line.partition("=")
            key = key.strip().removeprefix("export ").strip().upper()
            value = value.strip().strip("'\"")
            if sep and "HF" in key and "TOKEN" in key and value:
                return value
    return None


def hf_token(token_dataset_slug: str) -> str:
    """Kaggle Secret HF_API_TOKEN first, then the optional private token dataset."""
    try:
        from kaggle_secrets import UserSecretsClient

        token = UserSecretsClient().get_secret("HF_API_TOKEN")
        if token:
            status["token_source"] = "kaggle_secret"
            return token
    except Exception as e:  # noqa: BLE001 - no secret attached is expected when the dataset is used
        status["secret_error"] = type(e).__name__
    token = _token_from_dataset(token_dataset_slug)
    if token:
        status["token_source"] = "token_dataset"
        return token
    raise RuntimeError("no HF token: attach the HF_API_TOKEN Kaggle Secret (or the private token dataset)")


def libcuda_env() -> dict:
    """Kaggle lacks an unversioned libcuda.so, which JIT kernel builds link against."""
    link_dir = WORK / "libcuda-link"
    link_dir.mkdir(parents=True, exist_ok=True)
    for cand in ("/usr/local/nvidia/lib64/libcuda.so.1", "/usr/lib/x86_64-linux-gnu/libcuda.so.1"):
        if os.path.exists(cand) and not (link_dir / "libcuda.so").exists():
            os.symlink(cand, link_dir / "libcuda.so")
    return {"LIBRARY_PATH": f"{link_dir}:{os.environ.get('LIBRARY_PATH', '')}"}


def setup_env(name: str) -> Path:
    spec = ENVS[name]
    venv = WORK / f"venv-{name}"
    sh([sys.executable, "-m", "pip", "install", "-q", f"uv=={UV_VERSION}"])
    uv = "uv"
    env = {**os.environ, "UV_CACHE_DIR": str(WORK / "uv-cache")}
    sh([uv, "venv", str(venv), "--python", "3.12"], env=env)
    py = venv / "bin" / "python"
    if spec["code_deps"]:
        sh([uv, "pip", "install", "--python", str(py), *spec["pins"], str(CODE)], f"install_{name}.log", env=env)
    else:
        sh([uv, "pip", "install", "--python", str(py), *spec["pins"]], f"install_{name}.log", env=env)
        sh([uv, "pip", "install", "--python", str(py), "--no-deps", str(CODE)], f"install_{name}.log", env=env)
    freeze = subprocess.run([uv, "pip", "freeze", "--python", str(py)], capture_output=True, text=True, env=env)
    (OUT / "logs" / f"{name}_freeze.txt").write_text(freeze.stdout)
    return py


# Credential formats (mirrors src/llm_lab/secrets_scan.py; kept inline so the runner works before code is unpacked).
SECRET_RE = re.compile(
    r"\bhf_[A-Za-z0-9]{30,}|\bKGAT_[A-Za-z0-9]{20,}|\bgh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,}"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----"
)


def scrub(folder: Path, token: str) -> list[str]:
    """Redact the HF token and any credential-like string in every file about to be uploaded."""
    redacted = []
    for p in folder.rglob("*"):
        if not p.is_file():
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        clean = SECRET_RE.sub("[REDACTED]", text.replace(token, "[REDACTED]"))
        if clean != text:
            p.write_text(clean, encoding="utf-8")
            redacted.append(str(p.relative_to(OUT)))
    return redacted


def upload(token: str, repo: str) -> list[str]:
    """Scrub, then upload every run folder and the logs to the HF repo. Returns the uploaded run names."""
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    done = []
    for folder in (OUT / "runs", OUT / "logs"):
        if folder.exists():
            status.setdefault("redacted_files", []).extend(scrub(folder, token))
    runs = OUT / "runs"
    for run_dir in sorted(runs.iterdir()) if runs.exists() else []:
        api.upload_folder(
            repo_id=repo,
            folder_path=str(run_dir),
            path_in_repo=f"runs/{run_dir.name}",
            commit_message=f"Add run {run_dir.name} (job {JOB_ID})",
        )
        done.append(run_dir.name)
    api.upload_folder(
        repo_id=repo,
        folder_path=str(OUT / "logs"),
        path_in_repo=f"kaggle-logs/{JOB_ID}",
        commit_message=f"Add Kaggle logs for job {JOB_ID}",
    )
    return done


def run_commands(commands: list[list[str]], env: dict) -> None:
    """Run the job's commands in order and stop at the first failure.

    Later commands depend on earlier ones (an evaluation loads the adapter a training command wrote), so
    nothing runs after a failure. Sets status["result"] to "complete" or "command_failed"."""
    status["result"] = "complete"
    for i, argv in enumerate(commands):
        rc = sh(argv, f"command_{i}.log", env=env, check=False)
        step(f"command_{i}", rc=rc)
        if rc != 0:
            status.update(result="command_failed", failed_command=i, skipped_commands=list(range(i + 1, len(commands))))
            log(f"JOB FAILED: command {i} exited with {rc}; skipping the remaining commands")
            return


def main() -> None:
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    token, repo = None, None
    try:
        bundle = find_bundle()
        job = json.loads((bundle / "job.json").read_text())
        repo = job["hf_repo"]
        status.update({"job": job["job"], "git_sha": job["git_sha"]})
        CODE.mkdir(parents=True, exist_ok=True)
        with tarfile.open(bundle / "code.bundle", "r:gz") as tf:  # .tar.gz under a name Kaggle will not unpack
            tf.extractall(CODE, filter="data")
        (CODE / "GIT_SHA").write_text(job["git_sha"])
        step("bundle", git_sha=job["git_sha"], job=job["job"])
        token = hf_token(job["token_dataset_slug"])
        step("secret")
        sys.path.insert(0, str(CODE / "src"))
        from llm_lab.artifacts import DATA_VERSION, PUBLISHED_REVISION, restore_inputs

        if job["data_version"] != DATA_VERSION:
            raise RuntimeError(f"unsupported data version: {job['data_version']}")
        revision = job.get("inputs_revision") or PUBLISHED_REVISION  # job files written before the setting existed
        restore_inputs(CODE, repo, revision=revision, token=token)
        step("records_verified", hf_revision=revision)
        pythons = {}
        for name in job["envs"]:
            pythons[name] = setup_env(name)
            step("env_ready", env=name)
        env = {
            **os.environ,
            **libcuda_env(),
            "HF_TOKEN": token,
            "CUDA_VISIBLE_DEVICES": "0",
            "PYTHONUNBUFFERED": "1",
            "LLM_LAB_HF_REPO": repo,
        }

        def expand(c: str) -> str:
            if c.startswith("{python:") and c.endswith("}"):
                return str(pythons[c[len("{python:") : -1]])
            return c.replace("{code}", str(CODE)).replace("{out}", str(OUT)).replace("{job_id}", JOB_ID)

        run_commands([[expand(c) for c in cmd] for cmd in job["commands"]], env)
    except Exception:  # noqa: BLE001 - recorded in job_status.json, which the launcher checks
        status["result"] = "error"
        status["error"] = traceback.format_exc()[-3000:]
        log(status["error"])
    finally:
        if token and repo:
            try:
                status["uploaded_runs"] = upload(token, repo)
            except Exception:  # noqa: BLE001
                status["upload_error"] = traceback.format_exc()[-2000:]
                log("UPLOAD FAILED:\n" + status["upload_error"])
        step("done", result=status.get("result"))
        if token and repo:
            try:
                from huggingface_hub import HfApi

                sf = OUT / "job_status.json"
                sf.write_text(SECRET_RE.sub("[REDACTED]", sf.read_text().replace(token, "[REDACTED]")))
                HfApi(token=token).upload_file(
                    path_or_fileobj=str(sf),
                    path_in_repo=f"kaggle-logs/{JOB_ID}/job_status.json",
                    repo_id=repo,
                    commit_message=f"Job {JOB_ID} status: {status.get('result')}",
                )
            except Exception:  # noqa: BLE001 - the status file stays in the notebook output either way
                log("status upload failed")


if __name__ == "__main__":
    main()
