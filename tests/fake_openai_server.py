"""A tiny OpenAI-compatible streaming server for testing the benchmark client on a laptop (no GPU).

    python tests/fake_openai_server.py --port 8099

Replies with a fixed contract object, streamed in small chunks. Each "model" gets different
log-probabilities, so the adapter check can tell them apart. Accepts the cache-flush endpoints.
"""

from __future__ import annotations

import argparse
import json
import time
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODELS = ["qwen3-1.7b"]


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):  # quiet
        pass

    def _json(self, code: int, obj) -> None:
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/v1/models":
            self._json(200, {"data": [{"id": m} for m in MODELS]})
        elif self.path == "/metrics":
            body = b"fake_requests_total 1\n"
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self._json(200, {"ok": True})

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n) or b"{}")
        if self.path in ("/reset_prefix_cache", "/flush_cache"):
            self._json(200, {"flushed": True})
            return
        model = body.get("model", "")
        seed = zlib.crc32(model.encode()) % 7
        tag = zlib.crc32((model + json.dumps(body.get("messages", ""))).encode()) % 1000
        reply = (
            json.dumps({"type": "abstain", "reason": "insufficient_evidence", "confidence": tag / 1000})
            if seed % 2 and model != MODELS[0]
            else json.dumps({"type": "answer", "answer": f"Normandy {tag}"})
        )
        if not body.get("stream"):
            lp = [{"token": "x", "logprob": -(zlib.crc32(model.encode()) % 997) / 100} for _ in range(5)]
            message = {"content": reply}
            if body.get("tools"):
                fn = body["tools"][0]["function"]
                message = {
                    "content": None,
                    "tool_calls": [
                        {"id": "call_fixture", "type": "function", "function": {"name": fn["name"], "arguments": "{}"}}
                    ],
                }
            self._json(
                200,
                {"choices": [{"message": message, "finish_reason": "stop", "logprobs": {"content": lp}}]},
            )
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

        def send(obj) -> None:
            data = f"data: {obj if isinstance(obj, str) else json.dumps(obj)}\n\n".encode()
            self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
            self.wfile.flush()

        time.sleep(0.02)
        for i in range(0, len(reply), 4):
            send({"choices": [{"delta": {"content": reply[i : i + 4]}, "finish_reason": None}]})
            time.sleep(0.002)
        send({"choices": [{"delta": {}, "finish_reason": "stop"}]})
        send({"choices": [], "usage": {"prompt_tokens": None, "completion_tokens": len(reply) // 4}})
        send("[DONE]")
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()


class QuietServer(ThreadingHTTPServer):
    request_queue_size = 32

    def handle_error(self, request, client_address):  # client closed a kept-alive connection: not a test failure
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8099)
    a = ap.parse_args()
    QuietServer(("127.0.0.1", a.port), Handler).serve_forever()
