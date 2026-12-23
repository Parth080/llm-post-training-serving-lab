"""Diagnostic: check that vLLM and SGLang can serve the model with a LoRA adapter on a Kaggle T4.

Run it by hand when changing an engine pin or the GPU image, before a benchmark: replace <kaggle-user>
in kernel-metadata.json, then `kaggle kernels push -p scripts/kaggle/engine_check --accelerator
NvidiaTeslaT4`. It is standalone (no project code, no HF token: the base model is public). The pins
below should match configs/bench.toml and scripts/kaggle/runner/runner.py.

For each engine, in its own virtual environment:
  1. install the pinned build,
  2. start an OpenAI-compatible server for the base model plus a test LoRA adapter,
  3. send a plain request, a JSON-schema-constrained request, a tool-call request,
     a streaming request and an adapter request,
  4. record pass/fail, latency, peak GPU memory and the raw outputs,
  5. stop the server's process group (and nothing else).

The test adapter is randomly initialised, so the adapter request should change the
output relative to the base model. That shows the adapter is applied, not ignored.
Results go to engine_check.json; server logs and pip freezes sit next to it.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import traceback
import urllib.error
import urllib.request

OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath("engine_check_out")
WORK = "/tmp/llm-lab"
MODEL_ID = "Qwen/Qwen3-1.7B"
MODEL_REV = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
SERVED_NAME = "qwen3-1.7b"
ADAPTER_NAME = "test-lora"
UV_VERSION = "0.14.0"
VENV_PYTHON = "3.12"
GPU = "0"
MAX_LEN = 4096
INSTALL_TIMEOUT_S = 1500
READY_TIMEOUT_S = 1500  # first start may JIT-compile kernels on 4 CPUs
REQUEST_TIMEOUT_S = 120
STOP_GRACE_S = 60  # SIGTERM -> SIGKILL
GPU_IDLE_MIB = 1000  # below this the previous server's memory counts as released
GPU_RELEASE_WAIT_S = 60

ENGINES = {
    "vllm": {
        "pip": ["vllm==0.35.0"],
        "port": 8000,
        "attempts": [
            [],
            ["--enforce-eager"],
        ],
    },
    "sglang": {
        "pip": ["sglang==1.0.0"],
        "port": 30000,
        "attempts": [
            [],
            ["--attention-backend", "triton", "--sampling-backend", "pytorch"],
        ],
    },
}


def server_cmd(engine: str, py: str, model_dir: str, adapter_dir: str, port: int, extra: list[str]) -> list[str]:
    if engine == "vllm":
        return [
            os.path.join(os.path.dirname(py), "vllm"),
            "serve",
            model_dir,
            "--served-model-name",
            SERVED_NAME,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--dtype",
            "float16",
            "--max-model-len",
            str(MAX_LEN),
            "--gpu-memory-utilization",
            "0.85",
            "--enable-lora",
            "--max-lora-rank",
            "16",
            "--max-loras",
            "1",
            "--lora-modules",
            f"{ADAPTER_NAME}={adapter_dir}",
            "--enable-auto-tool-choice",
            "--tool-call-parser",
            "hermes",
            *extra,
        ]
    return [
        py,
        "-m",
        "sglang.launch_server",
        "--model-path",
        model_dir,
        "--served-model-name",
        SERVED_NAME,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--dtype",
        "float16",
        "--context-length",
        str(MAX_LEN),
        "--mem-fraction-static",
        "0.80",
        "--enable-lora",
        "--max-lora-rank",
        "16",
        "--max-loras-per-batch",
        "1",
        "--lora-paths",
        f"{ADAPTER_NAME}={adapter_dir}",
        "--tool-call-parser",
        "qwen",
        "--enable-metrics",
        *extra,
    ]


# ---------------------------------------------------------------- helpers


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sh(cmd: list[str], timeout: int, log_path: str | None = None, env: dict | None = None) -> dict:
    t0 = time.time()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
        out = {
            "rc": p.returncode,
            "seconds": round(time.time() - t0, 1),
            "stdout_tail": p.stdout[-3000:],
            "stderr_tail": p.stderr[-3000:],
        }
        if log_path:
            with open(log_path, "w") as f:
                f.write(p.stdout + "\n--- stderr ---\n" + p.stderr)
    except subprocess.TimeoutExpired:
        out = {"rc": None, "seconds": round(time.time() - t0, 1), "error": f"timeout after {timeout}s"}
    return out


def gpu_mem_used_mib() -> int | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "-i", GPU, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=20,
        ).stdout.strip()
        return int(out.splitlines()[0])
    except Exception:  # noqa: BLE001
        return None


def http_json(
    method: str, url: str, body: dict | None = None, timeout: int = REQUEST_TIMEOUT_S
) -> tuple[int, dict | str]:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read().decode()
            try:
                return r.status, json.loads(raw)
            except json.JSONDecodeError:
                return r.status, raw[:2000]
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()[:2000]
    except Exception as e:  # noqa: BLE001
        return -1, repr(e)


def chat(base: str, model: str, messages: list[dict], **kw) -> tuple[int, dict | str, float]:
    body = {
        "model": model,
        "messages": messages,
        "temperature": 0,
        "max_tokens": 64,
        "chat_template_kwargs": {"enable_thinking": False},
        **kw,
    }
    t0 = time.time()
    code, resp = http_json("POST", f"{base}/v1/chat/completions", body)
    return code, resp, round(time.time() - t0, 3)


def message_of(resp: dict | str) -> dict:
    if isinstance(resp, dict) and resp.get("choices"):
        return resp["choices"][0].get("message") or {}
    return {}


# ---------------------------------------------------------------- request checks

ARITH = [{"role": "user", "content": "What is 17 * 23? Reply with only the number."}]

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "integer"}, "confidence": {"type": "number"}},
    "required": ["answer", "confidence"],
    "additionalProperties": False,
}

WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            },
            "required": ["city", "unit"],
        },
    },
}


def first_token_logprob(resp: dict | str) -> float | None:
    try:
        return float(resp["choices"][0]["logprobs"]["content"][0]["logprob"])
    except (KeyError, IndexError, TypeError, ValueError):
        return None


def check_plain(base: str) -> dict:
    code, resp, secs = chat(base, SERVED_NAME, ARITH, max_tokens=16, logprobs=True, top_logprobs=1)
    content = message_of(resp).get("content")
    return {
        "ok": code == 200 and isinstance(content, str) and "391" in content,
        "http": code,
        "seconds": secs,
        "content": content,
        "first_logprob": first_token_logprob(resp),
        "raw": None if code == 200 else resp,
    }


def check_json_schema(base: str) -> dict:
    msgs = [{"role": "user", "content": "What is 12 + 30? Answer as JSON with fields answer and confidence (0 to 1)."}]
    code, resp, secs = chat(
        base,
        SERVED_NAME,
        msgs,
        max_tokens=64,
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "answer", "schema": ANSWER_SCHEMA, "strict": True},
        },
    )
    content = message_of(resp).get("content")
    parsed, parse_ok, schema_ok = None, False, False
    if isinstance(content, str):
        try:
            parsed = json.loads(content)
            parse_ok = True
            schema_ok = (
                isinstance(parsed, dict)
                and set(parsed) == {"answer", "confidence"}
                and isinstance(parsed["answer"], int)
                and isinstance(parsed["confidence"], (int, float))
            )
        except json.JSONDecodeError:
            pass
    return {
        "ok": code == 200 and parse_ok and schema_ok,
        "http": code,
        "seconds": secs,
        "parse_ok": parse_ok,
        "schema_ok": schema_ok,
        "answer_correct": bool(schema_ok and parsed["answer"] == 42),
        "content": content,
        "raw": None if code == 200 else resp,
    }


def check_tool_call(base: str) -> dict:
    msgs = [{"role": "user", "content": "What's the weather in Paris right now? Use celsius."}]
    code, resp, secs = chat(base, SERVED_NAME, msgs, max_tokens=128, tools=[WEATHER_TOOL], tool_choice="auto")
    msg = message_of(resp)
    calls = msg.get("tool_calls") or []
    name, args, args_ok = None, None, False
    if calls:
        fn = calls[0].get("function", {})
        name = fn.get("name")
        try:
            args = json.loads(fn.get("arguments") or "")
            args_ok = isinstance(args, dict) and "city" in args
        except (json.JSONDecodeError, TypeError):
            args = fn.get("arguments")
    return {
        "ok": code == 200 and name == "get_weather" and args_ok,
        "http": code,
        "seconds": secs,
        "native_tool_calls": len(calls),
        "tool_name": name,
        "arguments": args,
        "content": msg.get("content"),
        "raw": None if code == 200 else resp,
    }


def check_stream(base: str) -> dict:
    body = {
        "model": SERVED_NAME,
        "temperature": 0,
        "max_tokens": 80,
        "stream": True,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{"role": "user", "content": "Count from 1 to 20, separated by spaces."}],
    }
    req = urllib.request.Request(
        f"{base}/v1/chat/completions",
        data=json.dumps(body).encode(),
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    t0, ttft, chunks, text, done = time.time(), None, 0, [], False
    try:
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_S) as r:
            for line in r:
                line = line.decode().strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    done = True
                    break
                evt = json.loads(payload)
                delta = (evt.get("choices") or [{}])[0].get("delta") or {}
                piece = delta.get("content")
                if piece:
                    if ttft is None:
                        ttft = time.time() - t0
                    chunks += 1
                    text.append(piece)
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": repr(e)}
    total = time.time() - t0
    return {
        "ok": done and chunks > 1,
        "done_marker": done,
        "content_chunks": chunks,
        "ttft_s": round(ttft, 3) if ttft else None,
        "total_s": round(total, 3),
        "content": "".join(text),
    }


def adapter_model_name(engine: str) -> str:
    """How each engine addresses a LoRA adapter in the OpenAI `model` field.

    vLLM: the adapter's own name. SGLang: "<served-model>:<adapter>". SGLang silently
    serves the BASE model for an unrecognised name, so the wrong form looks like success.
    """
    return ADAPTER_NAME if engine == "vllm" else f"{SERVED_NAME}:{ADAPTER_NAME}"


def check_adapter(base: str, plain: dict, model: str) -> dict:
    """Pass only if the adapter request works AND visibly changes the output or its probabilities."""
    code, resp, secs = chat(base, model, ARITH, max_tokens=16, logprobs=True, top_logprobs=1)
    content = message_of(resp).get("content")
    lp, base_lp = first_token_logprob(resp), plain.get("first_logprob")
    lp_delta = abs(lp - base_lp) if lp is not None and base_lp is not None else None
    text_changed = (content != plain.get("content")) if code == 200 else None
    applied = bool(text_changed) or (lp_delta is not None and lp_delta > 1e-2)
    return {
        "ok": code == 200 and isinstance(content, str) and applied,
        "http": code,
        "seconds": secs,
        "model_field": model,
        "text_changed": text_changed,
        "first_logprob": lp,
        "logprob_delta_vs_base": lp_delta,
        "content": content,
        "raw": None if code == 200 else resp,
    }


# ---------------------------------------------------------------- setup


def ensure_uv() -> str:
    r = sh([sys.executable, "-m", "pip", "install", "-q", f"uv=={UV_VERSION}"], timeout=300)
    if r["rc"] != 0:
        raise RuntimeError(f"uv install failed: {r}")
    local = os.path.join(os.path.dirname(sys.executable), "uv")
    return local if os.path.exists(local) else (shutil.which("uv") or "uv")


def download_model() -> dict:
    from huggingface_hub import snapshot_download

    t0 = time.time()
    path = snapshot_download(
        MODEL_ID,
        revision=MODEL_REV,
        local_dir=f"{WORK}/models/qwen3-1.7b",
        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"],
    )
    return {"path": path, "seconds": round(time.time() - t0, 1)}


LORA_RANK = 8
LORA_ALPHA = 16


# Every linear layer in a Qwen3 decoder block: (module, input dim, output dim) from config.json.
def _qwen3_linear_shapes(cfg: dict) -> dict[str, tuple[int, int]]:
    h, inter = cfg["hidden_size"], cfg["intermediate_size"]
    nh, nkv = cfg["num_attention_heads"], cfg["num_key_value_heads"]
    hd = cfg.get("head_dim") or h // nh
    return {
        "self_attn.q_proj": (h, nh * hd),
        "self_attn.k_proj": (h, nkv * hd),
        "self_attn.v_proj": (h, nkv * hd),
        "self_attn.o_proj": (nh * hd, h),
        "mlp.gate_proj": (h, inter),
        "mlp.up_proj": (h, inter),
        "mlp.down_proj": (inter, h),
    }


def make_test_adapter(model_dir: str) -> dict:
    """Write a random LoRA adapter (rank 8, all linear layers) in PEFT's file format.

    Written directly with torch + safetensors instead of the peft library, because
    the Kaggle image's preinstalled peft and torchao versions conflict.
    """
    import torch
    from safetensors.torch import save_file

    t0 = time.time()
    with open(f"{model_dir}/config.json") as f:
        cfg = json.load(f)
    shapes = _qwen3_linear_shapes(cfg)
    gen = torch.Generator().manual_seed(0)
    tensors = {}
    for layer in range(cfg["num_hidden_layers"]):
        for module, (fan_in, fan_out) in shapes.items():
            prefix = f"base_model.model.model.layers.{layer}.{module}"
            # Non-zero B (PEFT's default is zero) so the adapter visibly changes outputs.
            tensors[f"{prefix}.lora_A.weight"] = (torch.randn(LORA_RANK, fan_in, generator=gen) / fan_in**0.5).half()
            tensors[f"{prefix}.lora_B.weight"] = (torch.randn(fan_out, LORA_RANK, generator=gen) * 0.1).half()
    out_dir = f"{WORK}/adapters/{ADAPTER_NAME}"
    os.makedirs(out_dir, exist_ok=True)
    save_file(tensors, f"{out_dir}/adapter_model.safetensors", metadata={"format": "pt"})
    target_modules = sorted(m.split(".")[-1] for m in shapes)
    adapter_cfg = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": MODEL_ID,
        "revision": MODEL_REV,
        "r": LORA_RANK,
        "lora_alpha": LORA_ALPHA,
        "lora_dropout": 0.0,
        "bias": "none",
        "target_modules": target_modules,
        "fan_in_fan_out": False,
        "modules_to_save": None,
        "use_rslora": False,
        "use_dora": False,
        "inference_mode": True,
    }
    with open(f"{out_dir}/adapter_config.json", "w") as f:
        json.dump(adapter_cfg, f, indent=2)
    params = sum(t.numel() for t in tensors.values())
    return {
        "path": out_dir,
        "target_modules": target_modules,
        "rank": LORA_RANK,
        "alpha": LORA_ALPHA,
        "adapter_params": params,
        "tensors": len(tensors),
        "seconds": round(time.time() - t0, 1),
    }


# ---------------------------------------------------------------- engine run


def _group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:  # macOS answers EPERM for a group whose only members are zombies
        return False
    return True


def stop(proc: subprocess.Popen) -> dict:
    """Stop the server's whole process group (started with start_new_session=True, so pgid == pid).

    Signalled even when the main process already exited: workers such as the engine core can outlive
    it and keep holding GPU memory. Nothing outside that group is touched."""
    pgid = proc.pid
    exit_code_before = proc.poll()
    how = "already_gone"
    if _group_alive(pgid):
        how = "sigterm"
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(pgid, signal.SIGTERM)
        deadline = time.monotonic() + STOP_GRACE_S
        while proc.poll() is None or _group_alive(pgid):  # poll() reaps the leader so it is not a zombie
            if time.monotonic() > deadline:
                break
            time.sleep(0.5)
        if _group_alive(pgid):
            how = "sigkill"
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(pgid, signal.SIGKILL)
    try:
        proc.wait(timeout=STOP_GRACE_S)
    except subprocess.TimeoutExpired:
        how += "+leader_not_reaped"
    deadline = time.monotonic() + GPU_RELEASE_WAIT_S
    while time.monotonic() < deadline:  # wait for GPU memory to be released before the next engine
        used = gpu_mem_used_mib()
        if used is None or used < GPU_IDLE_MIB:
            break
        time.sleep(2)
    return {
        "exit_code_before_stop": exit_code_before,
        "stopped_by": how,
        "group_alive_after": _group_alive(pgid),
        "gpu_mem_after_mib": gpu_mem_used_mib(),
    }


def libcuda_link_dir() -> dict:
    """Kaggle's image has libcuda.so.1 (driver) but no unversioned libcuda.so, so JIT kernel
    builds fail at link time with "cannot find -lcuda". Point LIBRARY_PATH at a symlink."""
    link_dir = f"{WORK}/libcuda-link"
    info: dict = {"dir": link_dir}
    out = subprocess.run(
        ["bash", "-c", "ldconfig -p | grep -E 'libcuda\\.so(\\.1)? '"], capture_output=True, text=True
    ).stdout
    candidates = [line.split("=>")[-1].strip() for line in out.splitlines() if "=>" in line]
    candidates += [
        p
        for p in [
            "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
            "/usr/local/nvidia/lib64/libcuda.so.1",
            "/usr/lib64/libcuda.so.1",
        ]
        if os.path.exists(p)
    ]
    info["candidates"] = candidates
    info["stub_exists"] = os.path.exists("/usr/local/cuda/lib64/stubs/libcuda.so")
    if not candidates:
        info["linked"] = None
        return info
    os.makedirs(link_dir, exist_ok=True)
    target = os.path.join(link_dir, "libcuda.so")
    if not os.path.lexists(target):
        os.symlink(candidates[0], target)
    info["linked"] = candidates[0]
    return info


def run_attempt(engine: str, py: str, model_dir: str, adapter_dir: str, extra: list[str], idx: int) -> dict:
    spec = ENGINES[engine]
    port = spec["port"]
    base = f"http://127.0.0.1:{port}"
    cmd = server_cmd(engine, py, model_dir, adapter_dir, port, extra)
    log_path = f"{OUT}/{engine}_server_attempt{idx}.log"
    link_dir = f"{WORK}/libcuda-link"
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": GPU,
        "HF_HUB_OFFLINE": "1",
        "PYTHONUNBUFFERED": "1",
        "LIBRARY_PATH": ":".join(p for p in [link_dir, os.environ.get("LIBRARY_PATH", "")] if p),
    }
    res: dict = {"attempt": idx, "extra_flags": extra, "command": cmd, "log": os.path.basename(log_path)}
    log(f"{engine}: starting server (attempt {idx}) {' '.join(extra)}")
    t0 = time.time()
    with open(log_path, "w") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    try:
        ready = False
        while time.time() - t0 < READY_TIMEOUT_S:
            if proc.poll() is not None:
                res["exited_early"] = proc.returncode
                break
            code, _ = http_json("GET", f"{base}/health", timeout=5)
            if code == 200:
                code_m, models = http_json("GET", f"{base}/v1/models", timeout=10)
                if code_m == 200:
                    ready = True
                    res["models"] = (
                        [m.get("id") for m in models.get("data", [])] if isinstance(models, dict) else models
                    )
                    break
            time.sleep(5)
        res["ready"] = ready
        res["startup_s"] = round(time.time() - t0, 1)
        if not ready:
            with open(log_path) as f:
                res["log_tail"] = f.read()[-4000:]
            return res
        log(f"{engine}: ready in {res['startup_s']}s, running checks")
        checks = {}
        for name, fn in [
            ("plain", check_plain),
            ("json_schema", check_json_schema),
            ("tool_call", check_tool_call),
            ("stream", check_stream),
        ]:
            try:
                checks[name] = fn(base)
            except Exception as e:  # noqa: BLE001
                checks[name] = {"ok": False, "error": repr(e)}
            log(f"{engine}: {name} ok={checks[name].get('ok')}")
        try:
            checks["adapter"] = check_adapter(base, checks["plain"], adapter_model_name(engine))
        except Exception as e:  # noqa: BLE001
            checks["adapter"] = {"ok": False, "error": repr(e)}
        log(
            f"{engine}: adapter ok={checks['adapter'].get('ok')} text_changed={checks['adapter'].get('text_changed')} "
            f"logprob_delta={checks['adapter'].get('logprob_delta_vs_base')}"
        )
        res["checks"] = checks
        res["gpu_mem_used_mib"] = gpu_mem_used_mib()
        code, metrics = http_json("GET", f"{base}/metrics", timeout=10)
        res["metrics_endpoint"] = code == 200
    finally:
        res["stop"] = stop(proc)
    return res


def run_engine(engine: str, uv: str, model_dir: str, adapter_dir: str) -> dict:
    spec = ENGINES[engine]
    venv = f"{WORK}/venv-{engine}"
    py = f"{venv}/bin/python"
    out: dict = {"pip": spec["pip"]}
    log(f"{engine}: creating venv and installing {spec['pip']}")
    env = {**os.environ, "UV_CACHE_DIR": f"{WORK}/uv-cache"}
    out["venv"] = sh([uv, "venv", venv, "--python", VENV_PYTHON], timeout=300, env=env)
    out["install"] = sh(
        [uv, "pip", "install", "--python", py, *spec["pip"]],
        timeout=INSTALL_TIMEOUT_S,
        log_path=f"{OUT}/{engine}_install.log",
        env=env,
    )
    log(f"{engine}: install rc={out['install']['rc']} in {out['install']['seconds']}s")
    if out["install"]["rc"] != 0:
        out["status"] = "install_failed"
        return out
    freeze = subprocess.run([uv, "pip", "freeze", "--python", py], capture_output=True, text=True, env=env)
    with open(f"{OUT}/{engine}_freeze.txt", "w") as f:
        f.write(freeze.stdout)
    out["attempts"] = []
    for i, extra in enumerate(spec["attempts"]):
        a = run_attempt(engine, py, model_dir, adapter_dir, extra, i)
        out["attempts"].append(a)
        if a.get("ready"):
            break
    last = out["attempts"][-1]
    if not last.get("ready"):
        out["status"] = "server_not_ready"
    else:
        all_ok = all(c.get("ok") for c in last["checks"].values())
        out["status"] = "all_checks_passed" if all_ok else "some_checks_failed"
    return out


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(WORK, exist_ok=True)
    result: dict = {
        "check_version": 3,
        "model": MODEL_ID,
        "revision": MODEL_REV,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "engines": {},
    }
    path = f"{OUT}/engine_check.json"

    def save() -> None:
        with open(path, "w") as f:
            json.dump(result, f, indent=2, default=str)

    try:
        uv = ensure_uv()
        log("downloading model")
        result["model_download"] = download_model()
        log("building random test adapter")
        result["adapter"] = make_test_adapter(result["model_download"]["path"])
        result["libcuda_link"] = libcuda_link_dir()
        log(f"libcuda link: {result['libcuda_link']}")
        save()
        for engine in ENGINES:
            try:
                result["engines"][engine] = run_engine(
                    engine, uv, result["model_download"]["path"], result["adapter"]["path"]
                )
            except Exception:  # noqa: BLE001
                result["engines"][engine] = {"status": "error", "traceback": traceback.format_exc()[-3000:]}
            save()
    except Exception:  # noqa: BLE001
        result["fatal"] = traceback.format_exc()[-3000:]
    result["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    save()
    summary = {e: r.get("status") for e, r in result["engines"].items()}
    log(f"summary: {summary}")
    print(json.dumps(result, indent=2, default=str)[:20000])


if __name__ == "__main__":
    main()
