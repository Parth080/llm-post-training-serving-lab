"""Serve the base model and every adapter on one engine, then run the benchmark workloads.

    python scripts/bench_serving.py --engine {vllm,sglang} --engine-python PY --out-dir OUT [--smoke | --followup]
    python scripts/bench_serving.py --engine fake --base-url http://127.0.0.1:8099 --out-dir OUT --smoke

Give exactly one of:
  --engine-python  python of the engine's virtualenv. The script downloads the base model and the adapters
                   named in configs/bench.toml from LLM_LAB_HF_REPO, starts the server with all adapters
                   loaded, and stops that server's process group at the end (also on error or interrupt).
                   This is how the Kaggle runner calls it (scripts/kaggle/launch.py, jobs serve-*).
  --base-url       an already running OpenAI-compatible server. With tests/fake_openai_server.py this
                   exercises the client on a laptop without a GPU.

Inputs (checked before anything is downloaded or started): the eval records and manifest (rebuilt by
scripts/prepare_data.py and scripts/make_eval_subset.py, or `uv run python -m llm_lab.artifacts restore`),
and data/bench/adapter_probes.json.

Steps: readiness (timed) -> check every adapter is really applied (output differs from base and between
adapters) -> for each cell: warm-up, flush the prefix cache, measure -> save. --followup instead runs base
JSON free/constrained pairs and native API tool calls.

Writes <out-dir>/bench-<engine>[-followup][-smoke]-<utc>-<sha>/:
    run.json        settings, flags, versions, startup time, KV-cache capacity, adapter checks, summaries
    requests.jsonl  one row per request (timings, output, token counts, verdict, errors)
    manifest.jsonl  the exact request manifest (identical across engines; its digest is in run.json)
    server.log      the engine's log;  metrics/*.txt  Prometheus snapshots before and after each cell
Exit code 0 only when the run completed.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import tomllib
import traceback
from collections.abc import Callable
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_lab import settings  # noqa: E402
from llm_lab.bench import workloads as W  # noqa: E402
from llm_lab.bench.stats import summarize  # noqa: E402
from llm_lab.contract import json_schema  # noqa: E402
from llm_lab.prompts import PROMPT_VERSION, chat_messages, tool_spec  # noqa: E402
from llm_lab.records import read_records  # noqa: E402
from llm_lab.verify import VERIFIER_VERSION, ModelOutput, verify  # noqa: E402

WORK = Path("/tmp/llm-lab")
PROBES = ROOT / "data" / "bench" / "adapter_probes.json"
MAX_LORA_RANK = 16  # every adapter in this project is rank <= 16; both servers preallocate for this rank
READY_POLL_S = 5
CONTROL_TIMEOUT_S = 30  # cache flush, metrics and server-info calls
STOP_GRACE_S = 60  # SIGTERM -> SIGKILL
GPU_IDLE_MIB = 1000  # below this the previous server's memory counts as released
GPU_RELEASE_WAIT_S = 60
SMOKE_CONCURRENCY = [1, 4]
MAX_CONNECTIONS = 512  # above the largest concurrency and burst size, so the client never queues
# --smoke: a few requests per workload, enough to exercise every code path on the real servers.
SMOKE = {
    "per_bucket": 2,
    "shared_prefix_groups": 3,
    "json_paired": 6,
    "bursts": 2,
    "per_burst": 6,
    "gap_s": 3.0,
    "warmup": 4,
}
# --followup sizes (not in the config: the follow-up is a small side experiment).
FOLLOWUP_JSON_PER_BUCKET = 8
FOLLOWUP_TOOLS_PER_BUCKET = 6
FOLLOWUP_CONCURRENCY = 8
WARMUP_CONCURRENCY = 8


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- GPU memory sampler


class GpuSampler(threading.Thread):
    """Polls nvidia-smi; keeps the peak overall and per phase label."""

    def __init__(self, interval: float = 0.5):
        super().__init__(daemon=True)
        self.interval, self.phase, self.peaks, self.stop_flag = interval, "idle", {}, False

    @staticmethod
    def used_mib() -> int | None:
        try:
            out = subprocess.run(
                ["nvidia-smi", "-i", "0", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=10,
            ).stdout
            return int(out.strip().splitlines()[0])
        except (OSError, ValueError, IndexError, subprocess.SubprocessError):
            return None

    def run(self) -> None:
        while not self.stop_flag:
            m = self.used_mib()
            if m is not None:
                self.peaks[self.phase] = max(self.peaks.get(self.phase, 0), m)
                self.peaks["overall"] = max(self.peaks.get("overall", 0), m)
            time.sleep(self.interval)


# ---------------------------------------------------------------- server lifecycle


def fetch_artifacts(cfg: dict, repo: str) -> tuple[str, dict[str, str]]:
    """Download the pinned base model and every adapter in the config from the HF model repo `repo`."""
    from huggingface_hub import snapshot_download

    m = cfg["model"]
    model_dir = snapshot_download(
        m["id"],
        revision=m["revision"],
        local_dir=str(WORK / "models" / "base"),
        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"],
    )
    adapters = {}
    for key, run in cfg["adapters"].items():
        d = snapshot_download(
            repo,
            allow_patterns=[f"adapters/{run}/adapter_config.json", f"adapters/{run}/adapter_model.safetensors"],
            local_dir=str(WORK / "adapters-hf"),
            token=settings.optional("HF_TOKEN"),
        )
        path = Path(d) / "adapters" / run
        if not (path / "adapter_model.safetensors").is_file():
            raise RuntimeError(f"adapter {key}: adapters/{run}/ not found in {repo}")
        acfg = json.loads((path / "adapter_config.json").read_text())
        if acfg.get("r", 0) > MAX_LORA_RANK:
            raise RuntimeError(f"adapter {key} has rank {acfg.get('r')}, above --max-lora-rank {MAX_LORA_RANK}")
        adapters[key] = str(path)
    return model_dir, adapters


def server_cmd(engine: str, py: str, cfg: dict, model_dir: str, adapters: dict[str, str], extra: list[str]) -> list:
    e, n = cfg["engines"][engine], len(adapters)
    common = ["--host", "127.0.0.1", "--port", str(e["port"]), "--served-model-name", cfg["served_name"]]
    if engine == "vllm":
        return [
            str(Path(py).parent / "vllm"),
            "serve",
            model_dir,
            *common,
            "--dtype",
            cfg["model"]["dtype"],
            "--max-model-len",
            str(cfg["max_model_len"]),
            "--seed",
            "0",
            "--enable-lora",
            "--max-lora-rank",
            str(MAX_LORA_RANK),
            "--max-loras",
            str(n),
            "--lora-modules",
            *[f"{k}={p}" for k, p in adapters.items()],
            *e["flags"],
            *extra,
        ]
    return [
        py,
        "-m",
        "sglang.launch_server",
        "--model-path",
        model_dir,
        *common,
        "--dtype",
        cfg["model"]["dtype"],
        "--context-length",
        str(cfg["max_model_len"]),
        "--random-seed",
        "0",
        "--enable-lora",
        "--max-lora-rank",
        str(MAX_LORA_RANK),
        "--max-loras-per-batch",
        str(n),
        "--lora-paths",
        *[f"{k}={p}" for k, p in adapters.items()],
        "--enable-metrics",
        *e["flags"],
        *extra,
    ]


def libcuda_env() -> dict:
    """Kaggle has libcuda.so.1 but no unversioned libcuda.so, which JIT kernel builds link against."""
    link = WORK / "libcuda-link"
    link.mkdir(parents=True, exist_ok=True)
    for cand in ("/usr/local/nvidia/lib64/libcuda.so.1", "/usr/lib/x86_64-linux-gnu/libcuda.so.1"):
        if os.path.exists(cand) and not (link / "libcuda.so").exists():
            os.symlink(cand, link / "libcuda.so")
    return {"LIBRARY_PATH": f"{link}:{os.environ.get('LIBRARY_PATH', '')}"}


def _group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:  # macOS answers EPERM for a group whose only members are zombies
        return False
    return True


def _signal_group(pgid: int, sig: signal.Signals) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError):  # the group is already gone
        os.killpg(pgid, sig)


def stop_server(proc: subprocess.Popen) -> dict:
    """Stop the server's whole process group, and nothing outside it.

    The server was started with start_new_session=True, so its process group id is its pid and the group
    holds exactly the server and the workers it spawned. The group is signalled even when the main process
    has already exited: workers such as the engine core can outlive it and keep holding GPU memory.
    """
    pgid = proc.pid
    exit_code_before = proc.poll()
    how = "already_gone"
    if _group_alive(pgid):
        how = "sigterm"
        _signal_group(pgid, signal.SIGTERM)
        deadline = time.monotonic() + STOP_GRACE_S
        while proc.poll() is None or _group_alive(pgid):  # poll() reaps the leader so it is not a zombie
            if time.monotonic() > deadline:
                break
            time.sleep(0.5)
        if _group_alive(pgid):
            how = "sigkill"
            _signal_group(pgid, signal.SIGKILL)
    try:
        proc.wait(timeout=STOP_GRACE_S)
    except subprocess.TimeoutExpired:
        how += "+leader_not_reaped"
    deadline = time.monotonic() + GPU_RELEASE_WAIT_S
    while time.monotonic() < deadline:  # the next engine must start on an empty GPU
        used = GpuSampler.used_mib()
        if used is None or used < GPU_IDLE_MIB:  # None: no nvidia-smi (laptop), nothing to wait for
            break
        time.sleep(2)
    return {
        "exit_code_before_stop": exit_code_before,
        "stopped_by": how,
        "group_alive_after": _group_alive(pgid),
        "gpu_mem_after_mib": GpuSampler.used_mib(),
    }


def kv_capacity(engine: str, log_text: str) -> dict:
    """KV-cache capacity as each engine reports it in its log (the comparable memory measure)."""
    pats = {
        "vllm": [
            r"GPU KV cache size:\s*([\d,]+)\s*tokens",
            r"Maximum concurrency for [\d,]+ tokens per request:\s*([\d.]+)x",
        ],
        "sglang": [r"max_total_num_tokens=(\d+)", r"KV Cache is allocated\.\s*#tokens:\s*(\d+)"],
    }
    found = {}
    for p in pats.get(engine, []):
        m = re.findall(p, log_text)
        if m:
            found[p] = m[-1]
    return found


# ---------------------------------------------------------------- client


async def _post_json(client: httpx.AsyncClient, url: str, body: dict | None = None) -> tuple[int, str]:
    """POST for control endpoints (cache flush). Failures are returned as http -1 and recorded by the caller."""
    try:
        r = await client.post(url, json=body or {}, timeout=CONTROL_TIMEOUT_S)
        return r.status_code, r.text[:500]
    except httpx.HTTPError as e:
        return -1, repr(e)[:300]


async def post_within(client: httpx.AsyncClient, url: str, body: dict, timeout_s: float) -> httpx.Response:
    """Non-streaming POST with a total deadline (httpx's own timeout limits each read, not the whole request).

    Raises TimeoutError when the deadline passes."""
    async with asyncio.timeout(timeout_s):
        return await client.post(url, json=body, timeout=timeout_s)


async def stream_chat(client: httpx.AsyncClient, base: str, body: dict, timeout_s: float) -> dict:
    """One streaming chat request, finished within `timeout_s` in total. Times are client perf_counter."""
    t0 = time.perf_counter()
    chunks: list[float] = []
    text: list[str] = []
    finish, usage, err, status = None, None, None, "ok"
    try:
        # asyncio.timeout bounds the whole request; httpx's timeout alone would only bound each read.
        async with (
            asyncio.timeout(timeout_s),
            client.stream("POST", f"{base}/v1/chat/completions", json=body, timeout=timeout_s) as r,
        ):
            if r.status_code != 200:
                status, err = "error", f"http {r.status_code}: {(await r.aread()).decode()[:300]}"
            else:
                async for line in r.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    evt = json.loads(payload)
                    if evt.get("usage"):
                        usage = evt["usage"]
                    for ch in evt.get("choices") or []:
                        piece = (ch.get("delta") or {}).get("content")
                        if piece:
                            chunks.append(time.perf_counter() - t0)
                            text.append(piece)
                        if ch.get("finish_reason"):
                            finish = ch["finish_reason"]
    except TimeoutError:
        status, err = "timeout", f"no completion within {timeout_s}s"
    except httpx.TimeoutException as e:  # a connect or read timeout before the total deadline
        status, err = "timeout", f"{type(e).__name__}: {str(e)[:300]}"
    except (httpx.HTTPError, ValueError, AttributeError, TypeError) as e:  # transport error or malformed event
        status, err = "error", f"{type(e).__name__}: {str(e)[:300]}"
    e2e = time.perf_counter() - t0
    gaps = [b - a for a, b in zip(chunks, chunks[1:], strict=False)]
    return {
        "status": status,
        "error": err,
        "text": "".join(text),
        "finish_reason": finish,
        "usage": usage,
        "ttft_s": round(chunks[0], 5) if chunks else None,
        "e2e_s": round(e2e, 5),
        "chunks": len(chunks),
        "mean_chunk_gap_s": round(sum(gaps) / len(gaps), 5) if gaps else None,
    }


def cell_plan(cfg: dict, smoke: bool) -> list[tuple[str, int | None, str]]:
    """The measured cells of the main benchmark, in run order: (cell name, concurrency or None, workload).

    Closed-loop cells are named <workload>@c<concurrency>; the open-loop burst is burst@open.
    scripts/bench_report.py checks a run against this list."""
    plan: list[tuple[str, int | None, str]] = [
        (f"quality@c{cfg['quality']['concurrency']}", cfg["quality"]["concurrency"], "quality")
    ]
    for workload in ("shared_prefix", "json_paired"):
        for c in SMOKE_CONCURRENCY if smoke else cfg[workload]["concurrency"]:
            plan.append((f"{workload}@c{c}", c, workload))
    plan.append(("burst@open", None, "burst"))
    return plan


class Bench:
    """Builds request bodies, sends requests and writes one row per request to requests.jsonl."""

    def __init__(
        self, args: argparse.Namespace, cfg: dict, base: str, records: dict, tok, out: Path, sampler: GpuSampler
    ):
        self.args, self.cfg, self.base, self.records, self.tok, self.out = args, cfg, base, records, tok, out
        self.sampler = sampler
        self.prompt_len: dict[str, int] = {}
        self.max_prompt = cfg["max_model_len"] - cfg["max_tokens"]
        self.req_file = open(out / "requests.jsonl", "a", encoding="utf-8")  # noqa: SIM115
        self.schema = json_schema()

    def model_field(self, key: str) -> str:
        served = self.cfg["served_name"]
        if key == "base":
            return served
        return key if self.args.engine == "vllm" else f"{served}:{key}"

    def messages(self, item_id: str) -> list[dict]:
        return chat_messages(self.records[item_id])

    def n_prompt(self, item_id: str) -> int:
        if item_id not in self.prompt_len:
            text = self.tok.apply_chat_template(
                self.messages(item_id), tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            self.prompt_len[item_id] = len(self.tok(text, add_special_tokens=False)["input_ids"])
        return self.prompt_len[item_id]

    def body(self, q: W.Request, max_tokens: int | None = None, **extra) -> dict:
        b = {
            "model": self.model_field(q.model),
            "messages": self.messages(q.item_id),
            "temperature": self.cfg["temperature"],
            "max_tokens": max_tokens or self.cfg["max_tokens"],
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False},
            **extra,
        }
        if q.constrained:
            b["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "output_contract", "schema": self.schema, "strict": True},
            }
        if q.workload == "native_tools":
            record = self.records[q.item_id]
            b.pop("stream_options")
            b.update(
                stream=False,
                tools=[{"type": "function", "function": tool_spec(t)} for t in record.tools],
                tool_choice="auto",
                messages=[
                    {
                        "role": "system",
                        "content": "When a listed tool fits, call it using the API tool interface. When no tool fits, "
                        'reply with {"type":"abstain","reason":"no_suitable_tool"}.',
                    },
                    *(m.model_dump() for m in record.messages),
                ],
            )
        return b

    async def native_one(self, client: httpx.AsyncClient, q: W.Request, row: dict) -> None:
        """A non-streaming request with the API `tools` field; scored as a native tool call or abstention."""
        record = self.records[q.item_id]
        row["expected_kind"] = record.expected.kind
        start = time.perf_counter()
        try:
            response = await post_within(
                client, f"{self.base}/v1/chat/completions", self.body(q), self.cfg["request_timeout_s"]
            )
            response.raise_for_status()
            choice = response.json()["choices"][0]
            message = choice["message"]
            calls = message.get("tool_calls") or []
            if not isinstance(calls, list) or any(
                not isinstance(call, dict) or not isinstance(call.get("function"), dict) for call in calls
            ):
                raise ValueError("malformed tool_calls response")
            verdict = verify(record, ModelOutput(message.get("content"), calls, choice.get("finish_reason")))
            native_required = record.expected.kind == "tool_call"
            wrong_channel = native_required and verdict.channel != "native"
            row.update(
                status="ok",
                text=message.get("content"),
                tool_calls=calls,
                finish_reason=choice.get("finish_reason"),
                channel=verdict.channel,
                correct=verdict.correct and not wrong_channel,
                outcome="missing_native_call" if verdict.correct and wrong_channel else verdict.outcome,
                parse_ok=verdict.parse_ok,
                schema_ok=verdict.schema_ok,
                truncated=verdict.details.get("truncated", False),
            )
        except (TimeoutError, httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as error:
            row.update(
                status="timeout" if isinstance(error, (TimeoutError, httpx.TimeoutException)) else "error",
                error=str(error)[:300],
                correct=False,
            )
        row["e2e_s"] = round(time.perf_counter() - start, 5)

    async def one(self, client: httpx.AsyncClient, q: W.Request, cell: str, t_start: float) -> dict:
        n_prompt = None if q.workload == "native_tools" else self.n_prompt(q.item_id)
        row = {**q.to_dict(), "cell": cell, "prompt_tokens_local": n_prompt}
        if n_prompt is None:
            await self.native_one(client, q, row)
        elif n_prompt > self.max_prompt:
            row.update({"status": "skipped", "skip_reason": "prompt_too_long"})
        else:
            t_send = time.perf_counter() - t_start
            res = await stream_chat(client, self.base, self.body(q), self.cfg["request_timeout_s"])
            row.update(res, t_send=round(t_send, 5), t_done=round(t_send + res["e2e_s"], 5))
            if res["status"] == "ok":
                row["output_tokens"] = len(self.tok(res["text"], add_special_tokens=False)["input_ids"])
                usage = res.get("usage") or {}
                row["prompt_tokens_server"] = usage.get("prompt_tokens")
                row["output_tokens_server"] = usage.get("completion_tokens")
                v = verify(self.records[q.item_id], ModelOutput(res["text"], finish_reason=res["finish_reason"]))
                row.update(
                    outcome=v.outcome,
                    correct=v.correct,
                    parse_ok=v.parse_ok,
                    schema_ok=v.schema_ok,
                    kind=v.kind,
                    truncated=v.details.get("truncated", False),
                )
        self.req_file.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.req_file.flush()
        return row

    async def closed_loop(
        self, client: httpx.AsyncClient, reqs: list[W.Request], concurrency: int, cell: str
    ) -> list[dict]:
        sem = asyncio.Semaphore(concurrency)
        t_start = time.perf_counter()

        async def run(q):
            async with sem:
                return await self.one(client, q, cell, t_start)

        return list(await asyncio.gather(*(run(q) for q in reqs)))

    async def open_loop(self, client: httpx.AsyncClient, reqs: list[W.Request], cell: str) -> list[dict]:
        t_start = time.perf_counter()

        async def run(q):
            await asyncio.sleep(max(0.0, q.arrival_s - (time.perf_counter() - t_start)))
            return await self.one(client, q, cell, t_start)

        return list(await asyncio.gather(*(run(q) for q in reqs)))

    async def snapshot(self, client: httpx.AsyncClient, name: str) -> None:
        """Save the Prometheus metrics (prefix-cache counters). Optional data: a failure is logged, not fatal."""
        try:
            r = await client.get(f"{self.base}/metrics", timeout=CONTROL_TIMEOUT_S)
            (self.out / "metrics").mkdir(exist_ok=True)
            (self.out / "metrics" / f"{name}.txt").write_text(r.text)
        except httpx.HTTPError as e:
            log(f"WARNING metrics snapshot {name} failed: {e!r}")

    async def flush_cache(self, client: httpx.AsyncClient) -> dict:
        """Empty the prefix cache so each cell starts cold. A failure is recorded in the cell; bench_report flags it."""
        path = "/reset_prefix_cache" if self.args.engine == "vllm" else "/flush_cache"
        code, text = await _post_json(client, f"{self.base}{path}")
        if code != 200:
            log(f"WARNING prefix-cache flush failed (http {code}): {text[:200]}")
        return {"endpoint": path, "http": code, "body": text[:200]}


async def adapter_checks(b: Bench, client: httpx.AsyncClient, probes: dict) -> dict:
    """Prove every adapter is applied, and that each name maps to its own weights, before any load.

    SGLang silently serves the base model for an unrecognised adapter name, so HTTP 200 proves nothing.
    The probe items are ones where, offline, every adapter answered differently from base and from each
    other. Each adapter must differ from base on all but at most one probe, and every pair of adapters
    must differ on at least one. Exact matches with the offline (L4, FP16) outputs are reported too.
    """
    items = probes["items"]

    async def answer(model_key: str, item_id: str) -> dict:
        q = W.Request(f"check/{model_key}/{item_id}", "check", item_id, model_key)
        body = b.body(q)
        body.pop("stream_options")
        body["stream"] = False
        r = await post_within(client, f"{b.base}/v1/chat/completions", body, b.cfg["request_timeout_s"])
        if r.status_code != 200:
            return {"http": r.status_code, "error": r.text[:300], "text": None}
        return {"http": 200, "text": r.json()["choices"][0]["message"].get("content")}

    keys = ["base", *b.cfg["adapters"]]
    texts: dict[str, dict[str, str | None]] = {}
    errors = {}
    for k in keys:
        texts[k] = {}
        for i in items:
            a = await answer(k, i)
            texts[k][i] = a["text"]
            if a["http"] != 200:
                errors[f"{k}/{i}"] = a
    out: dict = {"items": items, "errors": errors, "models": {}}
    for k in keys:
        offline = probes["offline"].get(k, {}).get("outputs", {})
        out["models"][k] = {
            "differs_from_base": sum(texts[k][i] != texts["base"][i] for i in items) if k != "base" else None,
            "matches_offline": sum(texts[k][i] == offline.get(i) for i in items),
            "texts": texts[k],
        }
    adapters = list(b.cfg["adapters"])
    for k in adapters:
        m = out["models"][k]
        m["applied"] = not errors and m["differs_from_base"] >= len(items) - 1
        log(
            f"adapter {k}: differs from base on {m['differs_from_base']}/{len(items)}, "
            f"matches its offline output on {m['matches_offline']}/{len(items)}"
        )
    same = [
        (x, y)
        for n, x in enumerate(adapters)
        for y in adapters[n + 1 :]
        if all(texts[x][i] == texts[y][i] for i in items)
    ]
    out["indistinguishable_adapter_pairs"] = same
    out["base_matches_offline"] = out["models"]["base"]["matches_offline"]
    out["all_applied"] = not errors and not same and all(out["models"][k]["applied"] for k in adapters)
    return out


def build_manifest(cfg: dict, records: dict, b: Bench, smoke: bool) -> dict[str, list[W.Request]]:
    seed, adapters = cfg["seed"], list(cfg["adapters"])
    eval_recs = sorted(records.values(), key=lambda r: r.id)
    q = cfg["quality"]
    quality = W.quality(eval_recs, ["base", *adapters], SMOKE["per_bucket"] if smoke else q["per_bucket"], seed)
    used = {r.item_id for r in quality}
    max_groups = SMOKE["shared_prefix_groups"] if smoke else None
    sp = W.shared_prefix(eval_recs, adapters, cfg["shared_prefix"]["min_questions"], max_groups, seed)
    used |= {r.item_id for r in sp}
    jp = W.json_paired(eval_recs, adapters, SMOKE["json_paired"] if smoke else cfg["json_paired"]["n"], seed, used)
    used |= {r.item_id for r in jp}
    bc = SMOKE if smoke else cfg["burst"]
    lengths = {
        r.id: b.n_prompt(r.id)
        for r in eval_recs
        if r.id not in used and r.id.startswith(("mmlu", "squad2", "bfcl-live_multiple", "gsm8k"))
    }
    burst = W.burst(
        eval_recs,
        adapters,
        bc["bursts"],
        bc["per_burst"],
        bc["gap_s"],
        seed,
        used,
        lengths,
    )
    used |= {r.item_id for r in burst}
    warm_pool = sorted((r for r in eval_recs if r.id not in used), key=lambda r: W._order(seed, "warm:" + r.id))
    warm = [
        W.Request(f"warmup/{i}/{r.id}", "warmup", r.id, adapters[i % len(adapters)])
        for i, r in enumerate(warm_pool[: SMOKE["warmup"] if smoke else cfg["warmup"]["requests"]])
    ]
    return {"warmup": warm, "quality": quality, "shared_prefix": sp, "json_paired": jp, "burst": burst}


def followup_manifest(cfg: dict, records: dict, smoke: bool) -> dict[str, list[W.Request]]:
    seed = cfg["seed"]
    all_records = list(records.values())
    json_ids = W.quality_items(all_records, 1 if smoke else FOLLOWUP_JSON_PER_BUCKET, seed)
    json_pairs = W.json_paired([records[i] for i in json_ids], ["base"], len(json_ids), seed, set())
    tool_records = [r for r in all_records if r.task == "tool_use" and r.tools]
    tool_ids = W.quality_items(tool_records, 1 if smoke else FOLLOWUP_TOOLS_PER_BUCKET, seed)
    native = [
        W.Request(f"native_tools/{model}/{i}", "native_tools", i, model)
        for model in ["base", *cfg["adapters"]]
        for i in tool_ids
    ]
    if not json_pairs or not native:
        raise ValueError("follow-up requires both held-out JSON and tool-use records")
    return {"base_json": json_pairs, "native_tools": native}


async def run_followup(b: Bench, run: dict, save: Callable[[], None], probes: dict) -> None:
    async with httpx.AsyncClient(timeout=None) as client:  # deadlines are set per request
        run["adapter_check"] = await adapter_checks(b, client, probes)
        save()
        if not run["adapter_check"]["all_applied"]:
            raise RuntimeError("adapter check failed before the follow-up")
        run["cells"] = {}
        pairs = await b.closed_loop(client, run["_manifest"]["base_json"], 1, "base_json")
        run["cells"]["base_json"] = {
            name: followup_summary([r for r in pairs if r["constrained"] is flag])
            for name, flag in (("free", False), ("constrained", True))
        }
        save()
        native = await b.closed_loop(client, run["_manifest"]["native_tools"], FOLLOWUP_CONCURRENCY, "native_tools")
        run["cells"]["native_tools"] = {
            model: {
                kind: followup_summary([r for r in native if r["model"] == model and r.get("expected_kind") == kind])
                for kind in ("tool_call", "abstain")
            }
            for model in ["base", *b.cfg["adapters"]]
        }
        if any(row["status"] != "ok" for row in [*pairs, *native]):
            raise RuntimeError("follow-up has failed or skipped requests; see requests.jsonl")


def followup_summary(rows: list[dict]) -> dict:
    summary = summarize(rows)
    summary["schema_ok"] = sum(bool(row.get("schema_ok")) for row in rows)
    summary["correct"] = sum(bool(row.get("correct")) for row in rows)
    return summary


async def run_workloads(b: Bench, run: dict, save: Callable[[], None], probes: dict) -> None:
    cfg, smoke = b.cfg, b.args.smoke
    limits = httpx.Limits(max_connections=MAX_CONNECTIONS, max_keepalive_connections=MAX_CONNECTIONS)
    deadline = time.time() + cfg["engine_time_budget_s"]
    async with httpx.AsyncClient(limits=limits, timeout=None) as client:  # deadlines are set per request
        man = run["_manifest"]
        run["adapter_check"] = await adapter_checks(b, client, probes)
        save()
        if not run["adapter_check"]["all_applied"]:
            summary = {k: v for k, v in run["adapter_check"].items() if k != "models"}
            raise RuntimeError(f"adapter check failed, refusing to benchmark: {json.dumps(summary)[:1500]}")

        run["cells"] = {}
        for cell, c, workload in cell_plan(cfg, smoke):
            reqs = man[workload]
            if time.time() > deadline:
                run["cells"][cell] = {"status": "skipped", "reason": "engine time budget exhausted"}
                log(f"SKIPPED {cell}: time budget exhausted")
                save()
                continue
            b.sampler.phase = f"warmup:{cell}"
            await b.closed_loop(client, man["warmup"], WARMUP_CONCURRENCY, f"warmup:{cell}")
            flush = await b.flush_cache(client)
            await b.snapshot(client, f"{cell}-before")
            b.sampler.phase = cell
            log(f"{cell}: {len(reqs)} requests (cache flush http {flush['http']})")
            t0 = time.time()
            rows = await b.open_loop(client, reqs, cell) if c is None else await b.closed_loop(client, reqs, c, cell)
            await b.snapshot(client, f"{cell}-after")
            measured = [r for r in rows if r.get("status") != "skipped"]
            summ = summarize(measured)
            summ.update(
                status="complete",
                wall_s=round(time.time() - t0, 1),
                skipped_prompt_too_long=sum(r.get("status") == "skipped" for r in rows),
                cache_flush=flush,
                gpu_peak_mib=b.sampler.peaks.get(cell),
            )
            if workload == "shared_prefix":
                summ["ttft_first_in_group"] = summarize([r for r in measured if r.get("first_in_group")])["ttft_s"]
                summ["ttft_later_in_group"] = summarize([r for r in measured if r.get("first_in_group") is False])[
                    "ttft_s"
                ]
            if workload == "json_paired":
                for tag, flag in (("free", False), ("constrained", True)):
                    summ[tag] = summarize([r for r in measured if r.get("constrained") is flag])
            mism = [r for r in measured if r.get("prompt_tokens_server") not in (None, r["prompt_tokens_local"])]
            summ["prompt_token_mismatch_vs_server"] = len(mism)
            run["cells"][cell] = summ
            log(
                f"{cell}: ok {summ['ok']}/{summ['requests']} errors {summ['errors']} timeouts {summ['timeouts']} "
                f"ttft p50 {summ['ttft_s']['p50']} e2e p95 {summ['e2e_s']['p95']} correct {summ['correct_rate']}"
            )
            save()


def engine_version(engine: str, py: str) -> str | None:
    r = subprocess.run([py, "-c", f"import {engine}; print({engine}.__version__)"], capture_output=True, text=True)
    return r.stdout.strip() or None


def check_engine_version(engine: str, version: str | None, cfg: dict) -> None:
    """The installed engine must be the version the config names, or the results would be mislabelled."""
    pinned = cfg["engines"][engine]["pip"].split("==", 1)[1]
    if version is None or version.split("+", 1)[0] != pinned:
        raise RuntimeError(f"{engine} {version} is installed but configs/bench.toml pins {pinned}")


def load_inputs(args: argparse.Namespace) -> tuple[dict, dict]:
    """Eval records and adapter probes, checked before any download or server start. Exits with a clear message."""
    manifest_path, records_dir = Path(args.eval_manifest), Path(args.records_dir)
    restore = "build them with scripts/prepare_data.py and scripts/make_eval_subset.py, or restore them"
    if not manifest_path.is_file():
        sys.exit(f"eval manifest not found: {manifest_path} ({restore})")
    wanted = set(json.loads(manifest_path.read_text())["eval_ids"])
    records = {}
    for split in ("test", "regression"):
        path = records_dir / f"{split}.jsonl"
        if not path.is_file():
            sys.exit(f"records not found: {path} ({restore})")
        records.update({r.id: r for r in read_records(path) if r.id in wanted})
    if len(records) != len(wanted):
        sys.exit(f"{len(wanted) - len(records)} eval ids from {manifest_path} are missing from {records_dir}")
    if not PROBES.is_file():
        sys.exit(f"adapter probes not found: {PROBES} ({restore})")
    probes = json.loads(PROBES.read_text())
    if not probes.get("items") or not isinstance(probes.get("offline"), dict):
        sys.exit(f"{PROBES} needs a non-empty 'items' list and an 'offline' mapping")
    if missing := [i for i in probes["items"] if i not in records]:
        sys.exit(f"adapter probe items are not in the eval records: {missing}")
    return records, probes


def wait_ready(proc: subprocess.Popen, base: str, timeout_s: float) -> bool:
    """True once the server lists its models; False if it exits or `timeout_s` passes first."""
    t0 = time.time()
    while time.time() - t0 < timeout_s and proc.poll() is None:
        try:
            if httpx.get(f"{base}/v1/models", timeout=READY_POLL_S).status_code == 200:
                return True
        except httpx.HTTPError:
            pass  # not listening yet
        time.sleep(READY_POLL_S)
    return False


def start_server(
    args: argparse.Namespace,
    cfg: dict,
    out: Path,
    model_dir: str,
    adapters: dict[str, str],
    run: dict,
    save: Callable[[], None],
) -> tuple[subprocess.Popen, str]:
    """Start the engine with every adapter loaded; retry once with the config's fallback flags. Returns (proc, url)."""
    e = cfg["engines"][args.engine]
    base = f"http://127.0.0.1:{e['port']}"
    env = {
        **os.environ,
        **libcuda_env(),
        "CUDA_VISIBLE_DEVICES": "0",
        "HF_HUB_OFFLINE": "1",
        "PYTHONUNBUFFERED": "1",
        "VLLM_SERVER_DEV_MODE": "1",  # exposes /reset_prefix_cache
    }
    env.pop("HF_TOKEN", None)  # the server never needs the token
    # Native tool calls (--followup) need each engine's parser for Qwen's tool-call format.
    parser_flags = []
    if args.followup:
        parser_flags = (
            ["--enable-auto-tool-choice", "--tool-call-parser", "hermes"]
            if args.engine == "vllm"
            else ["--tool-call-parser", "qwen"]
        )
    run["startup"] = []
    for attempt, extra in enumerate([[], e["fallback_flags"]]):
        cmd = server_cmd(args.engine, args.engine_python, cfg, model_dir, adapters, [*parser_flags, *extra])
        log(f"starting {args.engine} (attempt {attempt}): {' '.join(cmd)}")
        t0 = time.time()
        with open(out / "server.log", "a") as lf:  # the child keeps its own copy of the file descriptor
            proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        try:
            ready = wait_ready(proc, base, cfg["ready_timeout_s"])
        except BaseException:  # interrupted while starting: the caller has no handle on this server yet
            stop_server(proc)
            raise
        info = {"attempt": attempt, "command": cmd, "ready": ready, "startup_s": round(time.time() - t0, 1)}
        info["exit_code"] = proc.poll()
        run["startup"].append(info)
        save()
        if ready:
            log(f"{args.engine} ready in {info['startup_s']}s")
            return proc, base
        log(f"{args.engine} not ready (attempt {attempt}), exit code {proc.poll()}")
        info["stop"] = stop_server(proc)
    raise RuntimeError(f"{args.engine} server did not become ready; see server.log")


def sglang_server_info(base: str) -> dict:
    """The SGLang settings that decide memory and scheduling, as the server resolved them."""
    keep = (
        "disable_radix_cache",
        "mem_fraction_static",
        "max_total_num_tokens",
        "attention_backend",
        "sampling_backend",
        "grammar_backend",
        "chunked_prefill_size",
        "max_running_requests",
        "lora_backend",
    )
    try:
        si = httpx.get(f"{base}/get_server_info", timeout=CONTROL_TIMEOUT_S).json()
    except (httpx.HTTPError, ValueError) as ex:
        return {"error": repr(ex)[:200]}
    return {k: si.get(k) for k in keep if k in si}


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark one serving engine with the base model and every adapter.")
    ap.add_argument("--engine", required=True, choices=["vllm", "sglang", "fake"], help="engine under test")
    ap.add_argument(
        "--engine-python", default=None, help="python of the engine's venv; this script starts and stops the server"
    )
    ap.add_argument("--base-url", default=None, help="talk to an already running server instead")
    ap.add_argument("--config", default=str(ROOT / "configs" / "bench.toml"), help="benchmark config")
    ap.add_argument(
        "--records-dir", default=str(ROOT / "artifacts" / "data" / "data-v1" / "records"), help="eval records"
    )
    ap.add_argument(
        "--eval-manifest",
        default=str(ROOT / "data" / "manifests" / "data-v1" / "eval-core-v1.json"),
        help="ids of the eval items the workloads draw from",
    )
    ap.add_argument("--out-dir", required=True, help="parent directory of the run folder")
    ap.add_argument("--smoke", action="store_true", help="a few requests per workload")
    ap.add_argument("--followup", action="store_true", help="base JSON pairs and native API tool calls instead")
    args = ap.parse_args()
    if bool(args.engine_python) == bool(args.base_url):
        ap.error("give exactly one of --engine-python (managed server) or --base-url (running server)")
    if args.engine_python and args.engine == "fake":
        ap.error("--engine fake only works with --base-url")

    cfg = tomllib.loads(Path(args.config).read_text())
    records, probes = load_inputs(args)
    repo = settings.get("LLM_LAB_HF_REPO") if args.engine_python else None
    sha = (ROOT / "GIT_SHA").read_text().strip() if (ROOT / "GIT_SHA").exists() else None  # written by the runners
    if sha is None:
        r = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True)
        sha = r.stdout.strip() or "nogit"
    started = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    variant = ("-followup" if args.followup else "") + ("-smoke" if args.smoke else "")
    run_id = f"bench-{args.engine}{variant}-{started}-{sha[:7]}"
    out = Path(args.out_dir) / run_id
    out.mkdir(parents=True, exist_ok=True)
    run: dict = {
        "run_id": run_id,
        "stage": "bench",
        "engine": args.engine,
        "status": "running",
        "started_utc": started,
        "git_sha": sha,
        "command": sys.argv,
        "config": cfg,
        "workloads_version": W.WORKLOADS_VERSION,
        "prompt_version": PROMPT_VERSION,
        "verifier_version": VERIFIER_VERSION,
        "smoke": args.smoke,
        "followup": args.followup,
        "timing_method": (
            "client perf_counter; ttft = first non-empty content delta; e2e = until [DONE]; tpot = (e2e - ttft) /"
            " (tokens - 1) with output tokens counted by the same local tokenizer for both engines; chunk gap ="
            " mean gap between content chunks (engines may pack several tokens per chunk)"
        ),
    }

    def save() -> None:
        (out / "run.json").write_text(
            json.dumps({k: v for k, v in run.items() if not k.startswith("_")}, indent=2, default=str)
        )

    sampler = GpuSampler()
    sampler.start()
    proc = None
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(cfg["model"]["id"], revision=cfg["model"]["revision"])
        if args.engine_python:
            run["engine_version"] = engine_version(args.engine, args.engine_python)
            check_engine_version(args.engine, run["engine_version"], cfg)
            sampler.phase = "download"
            model_dir, adapters = fetch_artifacts(cfg, repo)
            run["adapters"] = {k: {"run": cfg["adapters"][k], "path": p} for k, p in adapters.items()}
            sampler.phase = "startup"
            proc, base = start_server(args, cfg, out, model_dir, adapters, run, save)
            run["models_listed"] = [
                m["id"] for m in httpx.get(f"{base}/v1/models", timeout=CONTROL_TIMEOUT_S).json().get("data", [])
            ]
            if args.engine == "sglang":
                run["server_info"] = sglang_server_info(base)
            run["gpu_mem_after_start_mib"] = GpuSampler.used_mib()
        else:
            base = args.base_url.rstrip("/")

        b = Bench(args, cfg, base, records, tok, out, sampler)
        man = (
            followup_manifest(cfg, records, args.smoke)
            if args.followup
            else build_manifest(cfg, records, b, args.smoke)
        )
        run["_manifest"] = man
        flat = [q for reqs in man.values() for q in reqs]
        with open(out / "manifest.jsonl", "w") as f:
            for q in flat:
                f.write(json.dumps(q.to_dict()) + "\n")
        run["manifest"] = {"requests": {k: len(v) for k, v in man.items()}, "sha256": W.manifest_digest(flat)}
        save()
        with b.req_file:
            asyncio.run((run_followup if args.followup else run_workloads)(b, run, save, probes))
        run["status"] = "complete"
    except BaseException as e:  # noqa: BLE001 - recorded, then the server is stopped
        run["status"] = "interrupted" if isinstance(e, KeyboardInterrupt) else "failed"
        run["error"] = traceback.format_exc()[-3000:]
        log(run["error"])
    finally:
        if proc is not None:
            if (out / "server.log").exists():
                run["kv_cache_capacity"] = kv_capacity(args.engine, (out / "server.log").read_text(errors="ignore"))
            run["stop"] = stop_server(proc)
        sampler.stop_flag = True
        run["gpu_peak_mib"] = sampler.peaks
        run["finished_utc"] = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        save()
    print(json.dumps({"run_id": run_id, "status": run["status"]}))
    return 0 if run["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
