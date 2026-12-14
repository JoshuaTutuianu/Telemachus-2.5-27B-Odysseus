#!/usr/bin/env python3
"""Minimal OpenAI proxy run inside the Odysseus container on 127.0.0.1:18080.

Forwards requests to laptop llama-server (http://100.75.62.38:8080).
Because llama-server rejects `logprobs=True` when combined with `tools + stream=True`,
this proxy calls llama-server with `stream=False, logprobs=True, top_logprobs=1`, logs
the exact request + per-token (id, token, logprob), and converts the response back to
standard OpenAI SSE chunks whenever Odysseus requested `stream=True`.
"""

from __future__ import annotations

import argparse
import http.server
import json
import socketserver
import threading
import time
from pathlib import Path
from typing import Any

import httpx


def make_handler(upstream: str, temperature: float, log_path: Path, lock: threading.Lock):
    upstream = upstream.rstrip("/")

    class ProxyHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _append_log(self, rec: dict[str, Any]) -> None:
            with lock:
                with log_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        def _forward_simple(self, method: str) -> None:
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = self.rfile.read(length) if length > 0 else None
            url = f"{upstream}{self.path}"
            headers = {
                k: v for k, v in self.headers.items()
                if k.lower() not in {"host", "content-length", "connection", "accept-encoding"}
            }
            with httpx.Client(timeout=60) as client:
                r = client.request(method, url, content=body, headers=headers)
            data = r.content
            self.send_response(r.status_code)
            for k, v in r.headers.items():
                if k.lower() in {"content-length", "transfer-encoding", "connection", "content-encoding"}:
                    continue
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            self._forward_simple("GET")

        def do_POST(self) -> None:
            if not self.path.startswith("/v1/chat/completions"):
                self._forward_simple("POST")
                return

            length = int(self.headers.get("Content-Length", "0") or "0")
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            payload = json.loads(raw_body.decode("utf-8"))

            orig_stream = bool(payload.get("stream", False))
            payload["stream"] = False
            payload.pop("stream_options", None)
            payload["temperature"] = temperature
            payload["logprobs"] = True
            payload["top_logprobs"] = 1
            payload.pop("seed", None)

            url = f"{upstream}{self.path}"
            t0 = time.monotonic()
            with httpx.Client(timeout=300) as client:
                r = client.post(url, json=payload, headers={"Content-Type": "application/json"})

            if r.status_code != 200:
                data = r.content
                self.send_response(r.status_code)
                self.send_header("Content-Type", r.headers.get("content-type", "application/json"))
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(data)
                return

            resp_json = r.json()
            choice = (resp_json.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            lp = choice.get("logprobs") or {}
            tokens: list[dict[str, Any]] = []
            for item in lp.get("content") or []:
                tokens.append({
                    "id": int(item["id"]),
                    "token": item.get("token", ""),
                    "logprob": float(item["logprob"]),
                })

            self._append_log({
                "elapsed_s": round(time.monotonic() - t0, 3),
                "request": {
                    "model": payload.get("model"),
                    "temperature": payload.get("temperature"),
                    "max_tokens": payload.get("max_tokens"),
                    "tools": payload.get("tools") or [],
                    "messages": payload.get("messages") or [],
                    "chat_template_kwargs": payload.get("chat_template_kwargs"),
                },
                "finish_reason": choice.get("finish_reason"),
                "assistant_message": msg,
                "tokens": tokens,
                "usage": resp_json.get("usage"),
            })

            if not orig_stream:
                if "logprobs" in choice:
                    choice["logprobs"] = None
                out = json.dumps(resp_json).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(out)
                return

            # Convert non-stream completion cleanly to OpenAI SSE chunks
            cid = resp_json.get("id", f"chatcmpl-{int(time.time())}")
            created = resp_json.get("created", int(time.time()))
            model = resp_json.get("model", payload.get("model", "bonsai"))
            finish_reason = choice.get("finish_reason", "stop")

            chunks: list[dict[str, Any]] = []
            if msg.get("reasoning_content"):
                chunks.append({
                    "id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                    "choices": [{"index": 0, "delta": {"role": "assistant", "reasoning_content": msg["reasoning_content"]}, "finish_reason": None}],
                })
            delta: dict[str, Any] = {"role": "assistant"}
            if msg.get("content"):
                delta["content"] = msg["content"]
            if msg.get("tool_calls"):
                tc_deltas = []
                for idx, tc in enumerate(msg["tool_calls"]):
                    tc_deltas.append({
                        "index": idx,
                        "id": tc.get("id") or f"call_{idx}",
                        "type": tc.get("type", "function"),
                        "function": {
                            "name": (tc.get("function") or {}).get("name", ""),
                            "arguments": (tc.get("function") or {}).get("arguments", ""),
                        },
                    })
                delta["tool_calls"] = tc_deltas
            if len(delta) > 1 or not chunks:
                chunks.append({
                    "id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                })
            final_chunk: dict[str, Any] = {
                "id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
            }
            if resp_json.get("usage"):
                final_chunk["usage"] = resp_json["usage"]
            chunks.append(final_chunk)

            body_bytes = b"".join(
                ("data: " + json.dumps(ch, separators=(",", ":")) + "\n\n").encode("utf-8")
                for ch in chunks
            ) + b"data: [DONE]\n\n"

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Content-Length", str(len(body_bytes)))
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                self.wfile.write(body_bytes)
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass

    return ProxyHandler


class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("--upstream", default="http://100.75.62.38:8080")
    parser.add_argument("--temperature", type=float, default=0.65)
    parser.add_argument("--log-file", type=Path, default=Path("/app/data/_rl_proxy_calls.jsonl"))
    args = parser.parse_args()

    args.log_file.parent.mkdir(parents=True, exist_ok=True)
    args.log_file.write_text("", encoding="utf-8")
    lock = threading.Lock()
    httpd = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(args.upstream, args.temperature, args.log_file, lock))
    print(f"PROXY_READY 127.0.0.1:{args.port}", flush=True)
    httpd.serve_forever()


if __name__ == "__main__":
    main()
