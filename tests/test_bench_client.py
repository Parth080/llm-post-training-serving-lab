"""bench_serving client and server lifecycle, on the laptop: the request deadline is total, and stopping a
server kills its whole process group even after the main process has exited."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest
from tests.script_loader import load_script

bench = load_script("scripts/bench_serving.py", "bench_serving_under_test")


class DripHandler(BaseHTTPRequestHandler):
    """Streams one content chunk every 0.1 s for 5 s: every read is quick, the whole response is slow."""

    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        try:
            for _ in range(50):
                data = f"data: {json.dumps({'choices': [{'delta': {'content': 'x'}}]})}\n\n".encode()
                self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
                self.wfile.flush()
                time.sleep(0.1)
        except (BrokenPipeError, ConnectionResetError):
            pass  # the client gave up, as it should


@pytest.fixture
def drip_server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), DripHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def test_stream_deadline_is_total_not_per_read(drip_server):
    async def go():
        async with httpx.AsyncClient() as client:
            return await bench.stream_chat(client, drip_server, {"stream": True}, timeout_s=0.5)

    t0 = time.perf_counter()
    res = asyncio.run(go())
    assert res["status"] == "timeout"
    assert res["error"] == "no completion within 0.5s"
    assert res["chunks"] >= 1  # it was receiving data; only the total deadline stops it
    assert time.perf_counter() - t0 < 3.0  # the server keeps dripping for 5 s; a per-read timeout never fires


def test_connection_error_is_an_error_row():
    async def go():
        async with httpx.AsyncClient() as client:
            return await bench.stream_chat(client, "http://127.0.0.1:9", {"stream": True}, timeout_s=2)

    res = asyncio.run(go())
    assert res["status"] == "error"
    assert res["error"].startswith("ConnectError")


def group_alive(pgid: int) -> bool:
    # Same check as production: macOS answers EPERM, not ESRCH, while the group's last members are zombies.
    return bench._group_alive(pgid)


def test_stop_server_kills_children_after_the_main_process_exited(monkeypatch):
    monkeypatch.setattr(bench.GpuSampler, "used_mib", staticmethod(lambda: None))
    # The leader exits at once; its child (standing in for an engine core) keeps running in the group.
    proc = subprocess.Popen(["sh", "-c", "sleep 300 & exit 0"], start_new_session=True)
    proc.wait(timeout=10)
    assert group_alive(proc.pid)

    result = bench.stop_server(proc)

    assert result["exit_code_before_stop"] == 0
    assert result["stopped_by"] in ("sigterm", "sigkill")
    deadline = time.monotonic() + 5
    while group_alive(proc.pid) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert not group_alive(proc.pid)


def test_stop_server_on_a_finished_group_is_a_no_op(monkeypatch):
    monkeypatch.setattr(bench.GpuSampler, "used_mib", staticmethod(lambda: None))
    proc = subprocess.Popen(["true"], start_new_session=True)
    proc.wait(timeout=10)
    assert bench.stop_server(proc)["stopped_by"] == "already_gone"


def test_stop_server_never_signals_outside_the_group(monkeypatch):
    monkeypatch.setattr(bench.GpuSampler, "used_mib", staticmethod(lambda: None))
    outsider = subprocess.Popen(["sleep", "300"], start_new_session=True)
    proc = subprocess.Popen(["sleep", "300"], start_new_session=True)
    try:
        bench.stop_server(proc)
        assert outsider.poll() is None
    finally:
        os.killpg(outsider.pid, signal.SIGKILL)
        outsider.wait()


def test_cell_plan_matches_the_config():
    cfg = {
        "quality": {"concurrency": 32},
        "shared_prefix": {"concurrency": [1, 8]},
        "json_paired": {"concurrency": [2]},
    }
    assert [name for name, _, _ in bench.cell_plan(cfg, smoke=False)] == [
        "quality@c32",
        "shared_prefix@c1",
        "shared_prefix@c8",
        "json_paired@c2",
        "burst@open",
    ]
    assert [c for _, c, _ in bench.cell_plan(cfg, smoke=True)] == [32, 1, 4, 1, 4, None]


def test_engine_version_must_match_the_config_pin():
    cfg = {"engines": {"vllm": {"pip": "vllm==0.35.0"}}}
    bench.check_engine_version("vllm", "0.35.0+cu130", cfg)
    with pytest.raises(RuntimeError, match="pins 0.35.0"):
        bench.check_engine_version("vllm", "0.36.0", cfg)
    with pytest.raises(RuntimeError):
        bench.check_engine_version("vllm", None, cfg)
