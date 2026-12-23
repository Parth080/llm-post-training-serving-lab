"""Launch a GPU job on Kaggle from the committed, pushed code.

    uv run python scripts/kaggle/launch.py JOB [--wait] [--token-dataset OWNER/NAME]

JOB is one of the names in JOBS below (eval-base-smoke, eval-base, sft-smoke, serve-bench-smoke,
serve-bench, serve-followup). Refuses to launch from a dirty tree or from a commit that isn't pushed, so
every run maps to code anyone can check out. Steps:
  1. git archive HEAD -> code.bundle (a .tar.gz, renamed because Kaggle auto-extracts archives)
     plus job.json (job id, git sha, commands); both are scanned for credentials
  2. create or version the private Kaggle dataset <user>/llm-lab-bundle and wait until it is ready
  3. push the private <user>/llm-lab-runner notebook (scripts/kaggle/runner/) with JOB_ID set, on a T4
  4. with --wait: poll until the notebook finishes, download its output to artifacts/kaggle/jobs/<job_id>/,
     and exit nonzero unless the job completed

Settings (environment or the gitignored .env, see .env.example):
  KAGGLE_USERNAME, KAGGLE_API_TOKEN   the one Kaggle account used. The Kaggle CLI runs with exactly these:
                                      every other KAGGLE_* variable is removed and its config and home
                                      directories point at an empty temporary directory, so ~/.kaggle,
                                      ~/.config/kaggle and other ambient credentials are never used.
  LLM_LAB_HF_REPO                     HF model repo the runner restores inputs from and publishes to
  LLM_LAB_KAGGLE_TOKEN_DATASET        optional, see below (--token-dataset overrides it)

HF token on Kaggle: attach a Kaggle Secret named HF_API_TOKEN to the runner notebook (Add-ons > Secrets).
Optional alternative: a private Kaggle dataset, owned by or shared with the account above, holding a
`*.env` file with a line such as `HF_TOKEN=hf_...`. Use a fine-grained token limited to LLM_LAB_HF_REPO
(the runner reads inputs from it and writes results to it).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from llm_lab import settings  # noqa: E402

DATASET_NAME = "llm-lab-bundle"
KERNEL_NAME = "llm-lab-runner"
ACCELERATOR = "NvidiaTeslaT4"
DATASET_READY_TIMEOUT_S = 600
DATASET_POLL_S = 10
KERNEL_POLL_S = 60
KERNEL_QUEUE_ALLOWANCE_S = 2 * 3600  # waiting for a T4, on top of the job's own time limit
MAX_STATUS_FAILURES = 10  # consecutive failed `kaggle kernels status` calls before giving up
KERNEL_DONE = ("COMPLETE", "ERROR", "CANCEL")
JOB_ID_MARKER = 'JOB_ID = "__JOB_ID__"'

VLLM, TRAIN, CODE, OUT = "{python:vllm}", "{python:train}", "{code}", "{out}"
EVAL = [VLLM, f"{CODE}/scripts/evaluate.py", "--out-dir", f"{OUT}/runs"]
SFT_SMOKE = "{job_id}"  # the job id already starts with the job name
TRAIN_SFT_SMOKE = [
    TRAIN,
    f"{CODE}/scripts/train_sft.py",
    "--config",
    f"{CODE}/configs/sft_smoke.toml",
    "--run-name",
    SFT_SMOKE,
    "--out-dir",
    f"{OUT}/runs",
]


def _bench(engine: str, *flags: str) -> list[str]:
    # The client runs in the vLLM venv (httpx, transformers, project code); --engine-python picks the server's venv.
    cmd = [VLLM, f"{CODE}/scripts/bench_serving.py", "--engine", engine, "--engine-python", "{python:" + engine + "}"]
    return [*cmd, "--out-dir", f"{OUT}/runs", *flags]


JOBS: dict[str, dict] = {
    # vLLM vs SGLang on one T4: base + 6 adapters, same manifest for both engines (configs/bench.toml).
    "serve-bench-smoke": {
        "envs": ["vllm", "sglang"],
        "timeout": 3 * 3600,
        "commands": [_bench("vllm", "--smoke"), _bench("sglang", "--smoke")],
    },
    "serve-bench": {
        "envs": ["vllm", "sglang"],
        "timeout": 7 * 3600,
        "commands": [_bench("vllm"), _bench("sglang")],
    },
    "serve-followup": {
        "envs": ["vllm", "sglang"],
        "timeout": 3 * 3600,
        "commands": [_bench("vllm", "--followup"), _bench("sglang", "--followup")],
    },
    "eval-base-smoke": {
        "envs": ["vllm"],
        "timeout": 3600,
        "commands": [
            [*EVAL, "--stage", "base", "--mode", "zero", "--per-source", "15"],
            [*EVAL, "--stage", "base", "--mode", "few", "--per-source", "15"],
        ],
    },
    "eval-base": {
        "envs": ["vllm"],
        "timeout": 4 * 3600,
        "commands": [
            [*EVAL, "--stage", "base", "--mode", "zero"],
            [*EVAL, "--stage", "base", "--mode", "few"],
        ],
    },
    # Train 3 steps and stop (simulated interruption), resume from the HF checkpoint with local state
    # wiped (as in a new session), finish, then load the adapter in vLLM and evaluate it.
    "sft-smoke": {
        "envs": ["train", "vllm"],
        "timeout": 3 * 3600,
        "commands": [
            [*TRAIN_SFT_SMOKE, "--stop-after-steps", "3"],
            [*TRAIN_SFT_SMOKE, "--fresh-local"],
            [
                *EVAL,
                "--stage",
                "sft-smoke",
                "--mode",
                "zero",
                "--per-source",
                "15",
                "--adapter",
                f"/tmp/llm-lab/ckpt/{SFT_SMOKE}/final-adapter",
            ],
        ],
    },
}


def run(cmd: list[str], env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, env=env)


def kaggle_env(config_dir: Path) -> dict[str, str]:
    """Environment for the Kaggle CLI: the configured account and nothing else.

    Every ambient KAGGLE_* variable is dropped. KAGGLE_CONFIG_DIR, HOME and XDG_CONFIG_HOME point at
    `config_dir` (an empty temporary directory), because the CLI otherwise falls back to kaggle.json,
    access_token or OAuth credentials under the home directory.
    """
    env = {key: value for key, value in os.environ.items() if not key.startswith("KAGGLE_")}
    env.update(
        {
            "KAGGLE_USERNAME": settings.get("KAGGLE_USERNAME"),
            "KAGGLE_API_TOKEN": settings.get("KAGGLE_API_TOKEN"),
            "KAGGLE_CONFIG_DIR": str(config_dir),
            "HOME": str(config_dir),
            "XDG_CONFIG_HOME": str(config_dir),
        }
    )
    return env


def token_dataset_slug(value: str | None) -> str | None:
    """Validate an optional OWNER/NAME dataset slug; exits with a message when malformed."""
    if not value:
        return None
    owner, sep, name = value.partition("/")
    if not (sep and owner and name) or "/" in name:
        sys.exit(f"token dataset must be OWNER/NAME, got {value!r}")
    return value


def require_pushed_clean_tree() -> str:
    if run(["git", "-C", str(ROOT), "status", "--porcelain"]).stdout.strip():
        sys.exit("refusing to launch: uncommitted changes (commit and push first)")
    sha = run(["git", "-C", str(ROOT), "rev-parse", "HEAD"]).stdout.strip()
    if run(["git", "-C", str(ROOT), "fetch", "-q", "origin"]).returncode != 0:
        sys.exit("refusing to launch: `git fetch origin` failed, cannot check that HEAD is pushed")
    if run(["git", "-C", str(ROOT), "branch", "-r", "--contains", sha]).stdout.strip() == "":
        sys.exit("refusing to launch: HEAD is not pushed")
    return sha


def check_bundle(bundle: Path) -> None:
    """List and scan everything about to be uploaded to Kaggle; abort on any credential."""
    import tarfile

    from llm_lab.secrets_scan import scan_paths

    with tempfile.TemporaryDirectory() as tmp, tarfile.open(bundle / "code.bundle", "r:gz") as tf:
        tf.extractall(tmp, filter="data")
        files = [p for p in Path(tmp).rglob("*") if p.is_file()]
        findings = scan_paths(files, Path(tmp))
        print(f"bundle: {len(files)} files from git HEAD, {sum(p.stat().st_size for p in files) // 1024} KiB")
    findings += scan_paths([bundle / "job.json"], bundle)
    if findings:
        sys.exit(f"refusing to upload bundle, possible credentials: {findings}")


def wait_for_dataset(
    dataset: str,
    env: dict[str, str],
    timeout_s: float = DATASET_READY_TIMEOUT_S,
    poll_s: float = DATASET_POLL_S,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    """Wait until the new dataset version is processed; exit if it is not ready within `timeout_s`."""
    waited, status = 0.0, ""
    while waited <= timeout_s:
        r = run(["kaggle", "datasets", "status", dataset], env=env)
        status = (r.stdout or r.stderr).strip()
        if r.returncode == 0 and "ready" in status.lower():
            print("dataset:", status)
            return
        sleep(poll_s)
        waited += poll_s
    sys.exit(f"dataset {dataset} not ready after {timeout_s:.0f}s (last status: {status!r}); not launching")


def wait_for_kernel(
    kernel: str,
    env: dict[str, str],
    timeout_s: float,
    poll_s: float = KERNEL_POLL_S,
    sleep: Callable[[float], None] = time.sleep,
) -> str:
    """Poll the notebook until it finishes and return its final status line. Exits on timeout, or when
    the status call keeps failing."""
    waited, failures = 0.0, 0
    while waited <= timeout_s:
        sleep(poll_s)
        waited += poll_s
        r = run(["kaggle", "kernels", "status", kernel], env=env)
        status = (r.stdout or r.stderr).strip()
        print(time.strftime("%H:%M:%S"), status)
        if r.returncode != 0:
            failures += 1
            if failures >= MAX_STATUS_FAILURES:
                sys.exit(f"`kaggle kernels status {kernel}` failed {failures} times in a row: {status}")
            continue
        failures = 0
        if any(k in status for k in KERNEL_DONE):
            return status
    sys.exit(f"notebook {kernel} still running after {timeout_s:.0f}s; check it on Kaggle")


def main() -> None:
    ap = argparse.ArgumentParser(description="Launch a GPU job on Kaggle from the committed, pushed code.")
    ap.add_argument("job", choices=sorted(JOBS), help="job to run")
    ap.add_argument(
        "--token-dataset",
        default=None,
        metavar="OWNER/NAME",
        help="private Kaggle dataset with the HF token (default: setting LLM_LAB_KAGGLE_TOKEN_DATASET; "
        "without either, the notebook uses its HF_API_TOKEN Kaggle Secret)",
    )
    ap.add_argument("--wait", action="store_true", help="wait for the notebook, download its output, check the result")
    args = ap.parse_args()
    if shutil.which("kaggle") is None:
        sys.exit("the Kaggle CLI is not on PATH: run this through `uv run` after `uv sync` (it is a dev dependency)")
    from llm_lab.artifacts import DATA_VERSION, inputs_revision

    user = settings.get("KAGGLE_USERNAME")
    hf_repo = settings.get("LLM_LAB_HF_REPO")
    token_dataset = token_dataset_slug(args.token_dataset or settings.optional("LLM_LAB_KAGGLE_TOKEN_DATASET"))
    dataset, kernel = f"{user}/{DATASET_NAME}", f"{user}/{KERNEL_NAME}"
    spec = JOBS[args.job]
    runner_src = (ROOT / "scripts" / "kaggle" / "runner" / "runner.py").read_text()
    if runner_src.count(JOB_ID_MARKER) != 1:
        sys.exit(f"runner.py must contain the line {JOB_ID_MARKER!r} exactly once")
    sha = require_pushed_clean_tree()
    job_id = f"{args.job}-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{sha[:7]}"

    with tempfile.TemporaryDirectory(prefix="kaggle-config-") as config_dir:
        env = kaggle_env(Path(config_dir))
        if token_dataset and run(["kaggle", "datasets", "status", token_dataset], env=env).returncode != 0:
            sys.exit(f"the Kaggle account {user} cannot access the token dataset {token_dataset}")

        bundle = ROOT / "artifacts" / "kaggle" / "bundle"
        bundle.mkdir(parents=True, exist_ok=True)
        for old in bundle.iterdir():
            old.unlink()
        subprocess.run(
            ["git", "-C", str(ROOT), "archive", "--format=tar.gz", "-o", str(bundle / "code.bundle"), sha], check=True
        )
        job = {
            "job_id": job_id,
            "job": args.job,
            "git_sha": sha,
            "envs": spec["envs"],
            "data_version": DATA_VERSION,
            "inputs_revision": inputs_revision(),
            "commands": spec["commands"],
            "hf_repo": hf_repo,
            # The runner finds the token file by this name in the dataset's mount path under /kaggle/input.
            "token_dataset_slug": token_dataset.split("/", 1)[1] if token_dataset else "",
        }
        (bundle / "job.json").write_text(json.dumps(job, indent=2))
        check_bundle(bundle)
        (bundle / "dataset-metadata.json").write_text(
            json.dumps({"title": DATASET_NAME, "id": dataset, "licenses": [{"name": "other"}]})
        )
        exists = run(["kaggle", "datasets", "status", dataset], env=env).returncode == 0
        cmd = (
            ["kaggle", "datasets", "version", "-p", str(bundle), "-m", job_id]
            if exists
            else ["kaggle", "datasets", "create", "-p", str(bundle)]
        )
        r = run(cmd, env=env)
        print(r.stdout.strip() or r.stderr.strip())
        if r.returncode != 0:
            sys.exit("dataset upload failed")
        wait_for_dataset(dataset, env)

        push = ROOT / "artifacts" / "kaggle" / "push"
        push.mkdir(parents=True, exist_ok=True)
        (push / "runner.py").write_text(runner_src.replace(JOB_ID_MARKER, f'JOB_ID = "{job_id}"'))
        meta = json.loads((ROOT / "scripts" / "kaggle" / "runner" / "kernel-metadata.json").read_text())
        meta.update(
            {
                "id": kernel,
                "enable_gpu": True,
                "enable_internet": True,
                "dataset_sources": [dataset, *([token_dataset] if token_dataset else [])],
            }
        )
        (push / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
        r = run(
            ["kaggle", "kernels", "push", "-p", str(push), "--accelerator", ACCELERATOR, "-t", str(spec["timeout"])],
            env=env,
        )
        print(r.stdout.strip() or r.stderr.strip())
        if r.returncode != 0:
            sys.exit("notebook launch failed")
        print("job_id:", job_id)
        if not args.wait:
            return
        final = wait_for_kernel(kernel, env, spec["timeout"] + KERNEL_QUEUE_ALLOWANCE_S)
        dest = ROOT / "artifacts" / "kaggle" / "jobs" / job_id
        dest.mkdir(parents=True, exist_ok=True)
        r = run(["kaggle", "kernels", "output", kernel, "-p", str(dest)], env=env)
        if r.returncode != 0:
            sys.exit(f"could not download the notebook output: {(r.stderr or r.stdout).strip()}")
    status_file = dest / "job_status.json"
    if not status_file.exists():
        sys.exit(f"notebook finished ({final}) but wrote no job_status.json; see {dest}")
    job_status = json.loads(status_file.read_text())
    result = job_status.get("result")
    print(f"job {job_id}: {result} (output in {dest})")
    if result != "complete":
        sys.exit(f"job {job_id} did not complete: {result}; see {status_file}")
    if job_status.get("upload_error"):
        sys.exit(f"job {job_id} completed but its upload to the HF repo failed; see {status_file}")


if __name__ == "__main__":
    main()
