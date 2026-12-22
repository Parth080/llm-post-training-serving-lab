"""Launch a GPU job on Kaggle from the committed, pushed code.

    uv run python scripts/kaggle/launch.py eval-base-smoke --account 2 [--wait]

Refuses to launch from a dirty tree or from a commit that isn't on GitHub, so every
run maps to code anyone can check out. Steps:
  1. git archive HEAD -> code.bundle (a .tar.gz, renamed because Kaggle auto-extracts archives)
     plus job.json (job id, git sha, commands)
  2. create or version the private Kaggle dataset `llm-lab-bundle`
  3. push the `llm-lab-runner` notebook with JOB_ID set, on a T4
  4. with --wait: poll until finished and download its output to artifacts/kaggle/jobs/<job_id>/

Configure KAGGLE_API_KEY_2 or KAGGLE_API_KEY_3, the matching LLM_LAB_KAGGLE_USER_2 or
LLM_LAB_KAGGLE_USER_3, and LLM_LAB_HF_REPO in the environment or gitignored .env.
The notebook needs an attached HF_API_TOKEN Kaggle Secret or an explicitly selected private token dataset.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from llm_lab.local_settings import get as setting  # noqa: E402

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


def run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def kaggle_env(account: str) -> dict[str, str]:
    if account not in {"2", "3"}:
        raise ValueError("select Kaggle account 2 or 3")
    env = {key: value for key, value in os.environ.items() if not key.startswith("KAGGLE_")}
    env["KAGGLE_API_TOKEN"] = setting(f"KAGGLE_API_KEY_{account}")
    return env


def require_pushed_clean_tree() -> str:
    if run(["git", "-C", str(ROOT), "status", "--porcelain"]).stdout.strip():
        sys.exit("refusing to launch: uncommitted changes (commit and push first)")
    sha = run(["git", "-C", str(ROOT), "rev-parse", "HEAD"]).stdout.strip()
    run(["git", "-C", str(ROOT), "fetch", "-q", "origin"])
    if run(["git", "-C", str(ROOT), "branch", "-r", "--contains", sha]).stdout.strip() == "":
        sys.exit("refusing to launch: HEAD is not pushed to GitHub")
    return sha


def check_bundle(bundle: Path) -> None:
    """List and scan everything about to be uploaded to Kaggle; abort on any credential."""
    import tarfile
    import tempfile

    sys.path.insert(0, str(ROOT / "src"))
    from llm_lab.secrets_scan import scan_paths

    with tempfile.TemporaryDirectory() as tmp, tarfile.open(bundle / "code.bundle", "r:gz") as tf:
        tf.extractall(tmp, filter="data")
        files = [p for p in Path(tmp).rglob("*") if p.is_file()]
        findings = scan_paths(files, Path(tmp))
        print(f"bundle: {len(files)} files from git HEAD, {sum(p.stat().st_size for p in files) // 1024} KiB")
    findings += scan_paths([bundle / "job.json"], bundle)
    if findings:
        sys.exit(f"refusing to upload bundle, possible credentials: {findings}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("job", choices=sorted(JOBS))
    ap.add_argument("--account", required=True, choices=("2", "3"), help="credential slot in the local settings")
    ap.add_argument("--token-dataset", help="optional existing private dataset slug (owner/name) for HF access")
    ap.add_argument("--wait", action="store_true")
    args = ap.parse_args()
    env = kaggle_env(args.account)
    user = setting(f"LLM_LAB_KAGGLE_USER_{args.account}")
    dataset, kernel = f"{user}/llm-lab-bundle", f"{user}/llm-lab-runner"
    token_dataset = args.token_dataset
    if token_dataset and (token_dataset.count("/") != 1 or not all(token_dataset.split("/"))):
        ap.error("--token-dataset must be owner/name")
    if token_dataset and run(["kaggle", "datasets", "status", token_dataset], env=env).returncode != 0:
        sys.exit("selected Kaggle account cannot access the private token dataset")
    spec = JOBS[args.job]
    sha = require_pushed_clean_tree()
    job_id = f"{args.job}-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{sha[:7]}"

    bundle = ROOT / "artifacts" / "kaggle" / "bundle"
    bundle.mkdir(parents=True, exist_ok=True)
    for old in bundle.iterdir():
        old.unlink()
    subprocess.run(
        ["git", "-C", str(ROOT), "archive", "--format=tar.gz", "-o", str(bundle / "code.bundle"), sha], check=True
    )
    (bundle / "job.json").write_text(
        json.dumps(
            {
                "job_id": job_id,
                "job": args.job,
                "git_sha": sha,
                "envs": spec["envs"],
                "data_version": "data-v1",
                "commands": spec["commands"],
                "hf_repo": setting("LLM_LAB_HF_REPO"),
                "token_dataset_slug": token_dataset.split("/", 1)[1] if token_dataset else "",
            },
            indent=2,
        )
    )
    check_bundle(bundle)
    (bundle / "dataset-metadata.json").write_text(
        json.dumps({"title": "llm-lab-bundle", "id": dataset, "licenses": [{"name": "other"}]})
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
    for _ in range(60):  # wait until the new dataset version is processed
        st = run(["kaggle", "datasets", "status", dataset], env=env).stdout.strip()
        if "ready" in st.lower():
            break
        time.sleep(10)
    print("dataset:", st)

    push = ROOT / "artifacts" / "kaggle" / "push"
    push.mkdir(parents=True, exist_ok=True)
    src = (ROOT / "scripts" / "kaggle" / "runner" / "runner.py").read_text()
    (push / "runner.py").write_text(src.replace('JOB_ID = "__JOB_ID__"', f'JOB_ID = "{job_id}"'))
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
        ["kaggle", "kernels", "push", "-p", str(push), "--accelerator", "NvidiaTeslaT4", "-t", str(spec["timeout"])],
        env=env,
    )
    print(r.stdout.strip() or r.stderr.strip())
    if r.returncode != 0:
        sys.exit("notebook launch failed")
    print("job_id:", job_id)
    if not args.wait:
        return
    while True:
        time.sleep(60)
        st = run(["kaggle", "kernels", "status", kernel], env=env).stdout
        print(time.strftime("%H:%M:%S"), st.strip())
        if any(k in st for k in ("COMPLETE", "ERROR", "CANCEL")):
            break
    dest = ROOT / "artifacts" / "kaggle" / "jobs" / job_id
    dest.mkdir(parents=True, exist_ok=True)
    run(["kaggle", "kernels", "output", kernel, "-p", str(dest)], env=env, check=True)
    status = dest / "job_status.json"
    print(status.read_text() if status.exists() else "no job_status.json in output")


if __name__ == "__main__":
    main()
