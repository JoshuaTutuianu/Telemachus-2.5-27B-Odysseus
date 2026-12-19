"""Unit tests for scripts/rl/container_proxy.py using a live local loopback mock upstream."""

from __future__ import annotations

import http.server
import json
import socketserver
import sys
import threading
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts" / "rl"))
import container_proxy as cp  # noqa: E402


class _MockUpstreamHandler(http.server.BaseHTTPRequestHandler):
    last_payload: dict = {}

    def log_message(self, fmt, *args):
        return

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0") or "0")
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        _MockUpstreamHandler.last_payload = body
        if self.path == "/v1/chat/completions":
            resp = {
                "id": "chatcmpl-test",
                "created": 1700000000,
                "model": body.get("model", "bonsai"),
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "reasoning_content": "Let me check notes.",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {"name": "manage_notes", "arguments": '{"action":"list"}'},
                                }
                            ],
                        },
                        "logprobs": {
                            "content": [
                                {"id": 101, "token": "Let", "logprob": -0.12},
                                {"id": 102, "token": " me", "logprob": -0.05},
                            ]
                        },
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
            }
            out = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)
        else:
            self.send_response(404)
            self.end_headers()


class _TCPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def test_container_proxy_stream_conversion_and_logprob_capture(tmp_path: Path) -> None:
    upstream_srv = _TCPServer(("127.0.0.1", 0), _MockUpstreamHandler)
    up_port = upstream_srv.server_address[1]
    up_thread = threading.Thread(target=upstream_srv.serve_forever, daemon=True)
    up_thread.start()

    log_file = tmp_path / "proxy_calls.jsonl"
    lock = threading.Lock()
    proxy_srv = cp.ThreadingHTTPServer(
        ("127.0.0.1", 0),
        cp.make_handler(f"http://127.0.0.1:{up_port}", 0.65, log_file, lock),
    )
    proxy_port = proxy_srv.server_address[1]
    proxy_thread = threading.Thread(target=proxy_srv.serve_forever, daemon=True)
    proxy_thread.start()

    try:
        with httpx.Client(timeout=10) as client:
            r = client.post(
                f"http://127.0.0.1:{proxy_port}/v1/chat/completions",
                json={"model": "bonsai", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
            )
            assert r.status_code == 200
            assert "text/event-stream" in r.headers.get("content-type", "")
            text = r.text
            assert "data: [DONE]" in text
            assert "reasoning_content" in text
            assert "manage_notes" in text

        # Upstream must have received stream=False and logprobs=True
        assert _MockUpstreamHandler.last_payload["stream"] is False
        assert _MockUpstreamHandler.last_payload["logprobs"] is True
        assert _MockUpstreamHandler.last_payload["temperature"] == 0.65

        # Log file must have captured exact tokens and logprobs
        logged = [json.loads(l) for l in log_file.read_text(encoding="utf-8").splitlines() if l.strip()]
        assert len(logged) == 1
        assert len(logged[0]["tokens"]) == 2
        assert logged[0]["tokens"][0] == {"id": 101, "token": "Let", "logprob": -0.12}
    finally:
        proxy_srv.shutdown()
        proxy_srv.server_close()
        upstream_srv.shutdown()
        upstream_srv.server_close()
