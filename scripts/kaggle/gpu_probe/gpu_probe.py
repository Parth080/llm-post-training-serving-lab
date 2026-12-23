"""Diagnostic: probe a Kaggle GPU session before installing serving engines.

Records GPU model, compute capability, driver and CUDA versions, precision support, disk, memory,
Python, preinstalled ML packages and internet access. Writes gpu_probe.json to the working directory
and prints it. Useful when the Kaggle image changes (for example, whether bf16 is real: the T4 reports
bf16 support but only emulates it, which is why everything here runs in fp16).

Run it by hand: replace <kaggle-user> in kernel-metadata.json, then
`kaggle kernels push -p scripts/kaggle/gpu_probe --accelerator NvidiaTeslaT4`. Standalone, no secrets.
"""

import importlib.metadata as md
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import urllib.request

OUT_DIR = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."


def run(cmd: list[str], timeout: int = 60) -> dict:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return {"rc": p.returncode, "out": p.stdout.strip()[-4000:], "err": p.stderr.strip()[-2000:]}
    except Exception as e:  # noqa: BLE001 - record any probe failure as data
        return {"rc": None, "error": repr(e)}


def pkg_versions(names: list[str]) -> dict:
    found = {}
    for n in names:
        try:
            found[n] = md.version(n)
        except md.PackageNotFoundError:
            found[n] = None
    return found


def torch_info() -> dict:
    try:
        import torch
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)}
    info = {"version": torch.__version__, "cuda_build": torch.version.cuda, "cuda_available": torch.cuda.is_available()}
    if torch.cuda.is_available():
        info["device_count"] = torch.cuda.device_count()
        info["devices"] = []
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            info["devices"].append(
                {
                    "name": p.name,
                    "capability": f"{p.major}.{p.minor}",
                    "total_mem_gib": round(p.total_memory / 2**30, 2),
                }
            )
        info["bf16_supported"] = torch.cuda.is_bf16_supported()
        info["arch_list"] = torch.cuda.get_arch_list()
        try:
            x = torch.randn(256, 256, device="cuda", dtype=torch.float16)
            info["fp16_matmul_ok"] = bool(torch.isfinite(x @ x).all().item())
        except Exception as e:  # noqa: BLE001
            info["fp16_matmul_ok"] = repr(e)
    return info


def internet_ok(url: str) -> bool | str:
    try:
        with urllib.request.urlopen(url, timeout=15) as r:
            return r.status == 200
    except Exception as e:  # noqa: BLE001
        return repr(e)


def os_release() -> dict:
    try:
        with open("/etc/os-release") as f:
            pairs = (line.strip().split("=", 1) for line in f if "=" in line)
            return {k: v.strip('"') for k, v in pairs if k in {"NAME", "VERSION_ID"}}
    except OSError:
        return {}


def main() -> None:
    t0 = time.time()
    result = {
        "probe_version": 1,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": sys.version,
        "platform": platform.platform(),
        "os_release": os_release(),
        "glibc": platform.libc_ver(),
        "cpu_count": os.cpu_count(),
        "nvidia_smi_query": run(
            ["nvidia-smi", "--query-gpu=index,name,driver_version,memory.total,compute_cap", "--format=csv,noheader"]
        ),
        "nvidia_smi_header": run(["bash", "-c", "nvidia-smi | head -4"]),
        "nvcc": run(["bash", "-c", "nvcc --version | tail -2"]),
        "torch": torch_info(),
        "packages": pkg_versions(
            [
                "torch",
                "transformers",
                "peft",
                "trl",
                "accelerate",
                "bitsandbytes",
                "datasets",
                "vllm",
                "sglang",
                "flash-attn",
                "xformers",
                "triton",
                "huggingface-hub",
                "numpy",
                "uv",
            ]
        ),
        "disk_free_gib": {
            p: round(shutil.disk_usage(p).free / 2**30, 1)
            for p in ["/kaggle/working", "/tmp", "/"]
            if os.path.exists(p)
        },
        "mem": run(["bash", "-c", "free -g | head -2"]),
        "internet": {
            "pypi": internet_ok("https://pypi.org/simple/pip/"),
            "huggingface": internet_ok("https://huggingface.co/api/models/Qwen/Qwen3-1.7B"),
        },
    }
    result["elapsed_s"] = round(time.time() - t0, 1)
    path = os.path.join(OUT_DIR, "gpu_probe.json")
    with open(path, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
