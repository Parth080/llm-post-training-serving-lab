"""Serve the base model and every adapter on one engine, then run the benchmark workloads.

    python scripts/bench_serving.py --engine vllm --engine-python /tmp/llm-lab/venv-vllm/bin/python --out-dir OUT
    python scripts/bench_serving.py --engine fake --base-url http://127.0.0.1:8099 --out-dir OUT --smoke   (laptop)

With --engine-python the script downloads the model and adapters, starts the server with all adapters
loaded, and stops only that server at the end (also on error or interrupt). With --base-url it talks
to a server that is already running, which is how the client is tested on a laptop.

Steps: readiness (timed) -> check every adapter is really applied (output or logprobs differ from base)
-> for each workload: warm-up, flush the prefix cache, measure -> save.

Writes <out-dir>/bench-<engine>-<utc>-<sha>/:
    run.json        settings, flags, versions, startup time, KV-cache capacity, adapter checks, summaries
    requests.jsonl  one row per request (timings, output, token counts, verdict, errors)
    manifest.jsonl  the exact request manifest (identical across engines; its digest is in run.json)
    server.log      the engine's log;  metrics/*.txt  Prometheus snapshots before and after each cell
"""

from __future__ import annotations

import argparse
import asyncio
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
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_lab.bench import workloads as W  # noqa: E402
from llm_lab.bench.stats import summarize  # noqa: E402
from llm_lab.contract import json_schema  # noqa: E402
from llm_lab.prompts import PROMPT_VERSION, chat_messages, tool_spec  # noqa: E402
from llm_lab.records import read_records  # noqa: E402
from llm_lab.verify import VERIFIER_VERSION, ModelOutput, verify  # noqa: E402

WORK = Path("/tmp/llm-lab")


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


def fetch_artifacts(cfg: dict) -> tuple[str, dict[str, str]]:
    from huggingface_hub import snapshot_download

    m = cfg["model"]
    model_dir = snapshot_download(
        m["id"],
        revision=m["revision"],
        local_dir=str(WORK / "models" / "base"),
        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"],
    )
    repo = os.environ["LLM_LAB_HF_REPO"]
    adapters = {}
    for key, run in cfg["adapters"].items():
        d = snapshot_download(
            repo,
            allow_patterns=[f"adapters/{run}/adapter_config.json", f"adapters/{run}/adapter_model.safetensors"],
            local_dir=str(WORK / "adapters-hf"),
            token=os.environ.get("HF_TOKEN"),
        )
        path = Path(d) / "adapters" / run
        acfg = json.loads((path / "adapter_config.json").read_text())
        if acfg.get("r", 0) > 16:
            raise RuntimeError(f"adapter {key} has rank {acfg.get('r')}, above --max-lora-rank 16")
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
            "16",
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
        "16",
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


def stop_server(proc: subprocess.Popen) -> dict:
    """Stop only the process group this script started."""
    if proc.poll() is not None:
        return {"already_exited": proc.returncode}
    pgid = os.getpgid(proc.pid)
    os.killpg(pgid, signal.SIGTERM)
    try:
        proc.wait(timeout=60)
        how = "sigterm"
    except subprocess.TimeoutExpired:
        os.killpg(pgid, signal.SIGKILL)
        proc.wait(timeout=30)
        how = "sigkill"
    for _ in range(30):
        used = GpuSampler.used_mib()
        if used is not None and used < 1000:
            break
        time.sleep(2)
    return {"stopped_by": how, "gpu_mem_after_mib": GpuSampler.used_mib()}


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


async def _post_json(client, url: str, body: dict | None = None) -> tuple[int, str]:
    try:
        r = await client.post(url, json=body or {}, timeout=30)
        return r.status_code, r.text[:500]
    except Exception as e:  # noqa: BLE001
        return -1, repr(e)[:300]


async def stream_chat(client, base: str, body: dict, timeout_s: float) -> dict:
    """One streaming chat request. Times come from the client clock (perf_counter)."""
    t0 = time.perf_counter()
    chunks: list[float] = []
    text: list[str] = []
    finish, usage, err, status = None, None, None, "ok"
    try:
        async with client.stream("POST", f"{base}/v1/chat/completions", json=body, timeout=timeout_s) as r:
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
    except Exception as e:  # noqa: BLE001
        name = type(e).__name__
        status, err = ("timeout" if "Timeout" in name else "error"), f"{name}: {str(e)[:300]}"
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


class Bench:
    def __init__(self, args, cfg: dict, base: str, records: dict, tok, out: Path, sampler: GpuSampler):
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

    async def native_one(self, client, q: W.Request, row: dict) -> None:
        import httpx

        record = self.records[q.item_id]
        row["expected_kind"] = record.expected.kind
        start = time.perf_counter()
        try:
            response = await client.post(
                f"{self.base}/v1/chat/completions", json=self.body(q), timeout=self.cfg["request_timeout_s"]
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
        except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as error:
            row.update(
                status="timeout" if isinstance(error, httpx.TimeoutException) else "error",
                error=str(error)[:300],
                correct=False,
            )
        row["e2e_s"] = round(time.perf_counter() - start, 5)

    async def one(self, client, q: W.Request, cell: str, t_start: float) -> dict:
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

    async def closed_loop(self, client, reqs: list[W.Request], concurrency: int, cell: str) -> list[dict]:
        sem = asyncio.Semaphore(concurrency)
        t_start = time.perf_counter()

        async def run(q):
            async with sem:
                return await self.one(client, q, cell, t_start)

        return list(await asyncio.gather(*(run(q) for q in reqs)))

    async def open_loop(self, client, reqs: list[W.Request], cell: str) -> list[dict]:
        t_start = time.perf_counter()

        async def run(q):
            await asyncio.sleep(max(0.0, q.arrival_s - (time.perf_counter() - t_start)))
            return await self.one(client, q, cell, t_start)

        return list(await asyncio.gather(*(run(q) for q in reqs)))

    async def snapshot(self, client, name: str) -> None:
        try:
            r = await client.get(f"{self.base}/metrics", timeout=20)
            (self.out / "metrics").mkdir(exist_ok=True)
            (self.out / "metrics" / f"{name}.txt").write_text(r.text)
        except Exception as e:  # noqa: BLE001
            log(f"metrics snapshot {name} failed: {e!r}")

    async def flush_cache(self, client) -> dict:
        path = "/reset_prefix_cache" if self.args.engine == "vllm" else "/flush_cache"
        code, text = await _post_json(client, f"{self.base}{path}")
        return {"endpoint": path, "http": code, "body": text[:200]}


async def adapter_checks(b: Bench, client, probes: dict) -> dict:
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
        r = await client.post(f"{b.base}/v1/chat/completions", json=body, timeout=b.cfg["request_timeout_s"])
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
    quality = W.quality(eval_recs, ["base", *adapters], 2 if smoke else q["per_bucket"], seed)
    used = {r.item_id for r in quality}
    sp = W.shared_prefix(eval_recs, adapters, cfg["shared_prefix"]["min_questions"], 3 if smoke else None, seed)
    used |= {r.item_id for r in sp}
    jp = W.json_paired(eval_recs, adapters, 6 if smoke else cfg["json_paired"]["n"], seed, used)
    used |= {r.item_id for r in jp}
    bc = cfg["burst"]
    lengths = {
        r.id: b.n_prompt(r.id)
        for r in eval_recs
        if r.id not in used and r.id.startswith(("mmlu", "squad2", "bfcl-live_multiple", "gsm8k"))
    }
    burst = W.burst(
        eval_recs,
        adapters,
        2 if smoke else bc["bursts"],
        6 if smoke else bc["per_burst"],
        3.0 if smoke else bc["gap_s"],
        seed,
        used,
        lengths,
    )
    used |= {r.item_id for r in burst}
    warm_pool = sorted((r for r in eval_recs if r.id not in used), key=lambda r: W._order(seed, "warm:" + r.id))
    warm = [
        W.Request(f"warmup/{i}/{r.id}", "warmup", r.id, adapters[i % len(adapters)])
        for i, r in enumerate(warm_pool[: 4 if smoke else cfg["warmup"]["requests"]])
    ]
    return {"warmup": warm, "quality": quality, "shared_prefix": sp, "json_paired": jp, "burst": burst}


def followup_manifest(cfg: dict, records: dict, smoke: bool) -> dict[str, list[W.Request]]:
    seed = cfg["seed"]
    all_records = list(records.values())
    json_ids = W.quality_items(all_records, 1 if smoke else 8, seed)
    json_pairs = W.json_paired([records[i] for i in json_ids], ["base"], len(json_ids), seed, set())
    tool_records = [r for r in all_records if r.task == "tool_use" and r.tools]
    tool_ids = W.quality_items(tool_records, 1 if smoke else 6, seed)
    native = [
        W.Request(f"native_tools/{model}/{i}", "native_tools", i, model)
        for model in ["base", *cfg["adapters"]]
        for i in tool_ids
    ]
    if not json_pairs or not native:
        raise ValueError("follow-up requires both held-out JSON and tool-use records")
    return {"base_json": json_pairs, "native_tools": native}


async def run_followup(b: Bench, run: dict, save) -> None:
    import httpx

    async with httpx.AsyncClient(timeout=None) as client:
        probes = json.loads((ROOT / "data" / "bench" / "adapter_probes.json").read_text())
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
        native = await b.closed_loop(client, run["_manifest"]["native_tools"], 8, "native_tools")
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


async def run_workloads(b: Bench, run: dict, save) -> None:
    import httpx

    cfg, smoke = b.cfg, b.args.smoke
    limits = httpx.Limits(max_connections=512, max_keepalive_connections=512)
    deadline = time.time() + cfg["engine_time_budget_s"]
    async with httpx.AsyncClient(limits=limits, timeout=None) as client:
        man = run["_manifest"]
        probes = json.loads((ROOT / "data" / "bench" / "adapter_probes.json").read_text())
        run["adapter_check"] = await adapter_checks(b, client, probes)
        save()
        if not run["adapter_check"]["all_applied"]:
            summary = {k: v for k, v in run["adapter_check"].items() if k != "models"}
            raise RuntimeError(f"adapter check failed, refusing to benchmark: {json.dumps(summary)[:1500]}")

        cells = [("quality", cfg["quality"]["concurrency"], man["quality"])]
        conc = [1, 4] if smoke else None
        cells += [("shared_prefix", c, man["shared_prefix"]) for c in (conc or cfg["shared_prefix"]["concurrency"])]
        cells += [("json_paired", c, man["json_paired"]) for c in (conc or cfg["json_paired"]["concurrency"])]
        cells += [("burst", None, man["burst"])]
        run["cells"] = {}
        for workload, c, reqs in cells:
            cell = f"{workload}@c{c}" if c else f"{workload}@open"
            if time.time() > deadline:
                run["cells"][cell] = {"status": "skipped", "reason": "engine time budget exhausted"}
                log(f"SKIPPED {cell}: time budget exhausted")
                save()
                continue
            b.sampler.phase = f"warmup:{cell}"
            await b.closed_loop(client, man["warmup"], min(8, len(man["warmup"])), f"warmup:{cell}")
            flush = await b.flush_cache(client)
            await b.snapshot(client, f"{cell}-before")
            b.sampler.phase = cell
            log(f"{cell}: {len(reqs)} requests (cache flush http {flush['http']})")
            t0 = time.time()
            rows = (
                await b.open_loop(client, reqs, cell)
                if workload == "burst"
                else await b.closed_loop(client, reqs, c, cell)
            )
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


def engine_version(engine: str, py: str | None) -> str | None:
    if not py:
        return None
    mod = "vllm" if engine == "vllm" else "sglang"
    r = subprocess.run([py, "-c", f"import {mod}; print({mod}.__version__)"], capture_output=True, text=True)
    return r.stdout.strip() or None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True, choices=["vllm", "sglang", "fake"])
    ap.add_argument("--engine-python", default=None, help="python of the engine's venv; starts and stops the server")
    ap.add_argument("--base-url", default=None, help="use an already running server instead")
    ap.add_argument("--config", default=str(ROOT / "configs" / "bench.toml"))
    ap.add_argument("--records-dir", default=str(ROOT / "artifacts" / "data" / "data-v1" / "records"))
    ap.add_argument("--eval-manifest", default=str(ROOT / "data" / "manifests" / "data-v1" / "eval-core-v1.json"))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--smoke", action="store_true", help="a few requests per workload")
    ap.add_argument("--followup", action="store_true", help="base JSON pairs and native API tool calls")
    args = ap.parse_args()
    if bool(args.engine_python) == bool(args.base_url):
        sys.exit("give exactly one of --engine-python (managed server) or --base-url (running server)")

    cfg = tomllib.loads(Path(args.config).read_text())
    sha = (ROOT / "GIT_SHA").read_text().strip() if (ROOT / "GIT_SHA").exists() else None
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

        manifest = json.loads(Path(args.eval_manifest).read_text())
        wanted = set(manifest["eval_ids"])
        records = {}
        for split in ("test", "regression"):
            for r in read_records(Path(args.records_dir) / f"{split}.jsonl"):
                if r.id in wanted:
                    records[r.id] = r
        if len(records) != len(wanted):
            raise RuntimeError(f"{len(wanted) - len(records)} eval ids missing from the records")
        tok = AutoTokenizer.from_pretrained(cfg["model"]["id"], revision=cfg["model"]["revision"])

        if args.engine_python:
            sampler.phase = "download"
            model_dir, adapters = fetch_artifacts(cfg)
            run["adapters"] = {k: {"run": cfg["adapters"][k], "path": p} for k, p in adapters.items()}
            run["engine_version"] = engine_version(args.engine, args.engine_python)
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
            import httpx

            run["startup"] = []
            parser_flags = (
                (
                    ["--enable-auto-tool-choice", "--tool-call-parser", "hermes"]
                    if args.engine == "vllm"
                    else ["--tool-call-parser", "qwen"]
                )
                if args.followup
                else []
            )
            for attempt, extra in enumerate([[], e["fallback_flags"]]):
                cmd = server_cmd(args.engine, args.engine_python, cfg, model_dir, adapters, [*parser_flags, *extra])
                log(f"starting {args.engine} (attempt {attempt}): {' '.join(cmd)}")
                sampler.phase = "startup"
                t0 = time.time()
                lf = open(out / "server.log", "a")  # noqa: SIM115
                proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, start_new_session=True)
                ready = False
                while time.time() - t0 < cfg["ready_timeout_s"] and proc.poll() is None:
                    try:
                        if httpx.get(f"{base}/v1/models", timeout=5).status_code == 200:
                            ready = True
                            break
                    except httpx.HTTPError:
                        pass
                    time.sleep(5)
                info = {"attempt": attempt, "command": cmd, "ready": ready, "startup_s": round(time.time() - t0, 1)}
                info["exit_code"] = proc.poll()
                run["startup"].append(info)
                save()
                if ready:
                    log(f"{args.engine} ready in {info['startup_s']}s")
                    break
                log(f"{args.engine} not ready (attempt {attempt}), exit code {proc.poll()}")
                stop_server(proc)
                proc = None
            if proc is None:
                raise RuntimeError(f"{args.engine} server did not become ready")
            run["models_listed"] = [m["id"] for m in httpx.get(f"{base}/v1/models", timeout=10).json().get("data", [])]
            if args.engine == "sglang":
                try:
                    si = httpx.get(f"{base}/get_server_info", timeout=10).json()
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
                    run["server_info"] = {k: si.get(k) for k in keep if k in si}
                except Exception as ex:  # noqa: BLE001
                    run["server_info"] = {"error": repr(ex)[:200]}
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
            asyncio.run((run_followup if args.followup else run_workloads)(b, run, save))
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
