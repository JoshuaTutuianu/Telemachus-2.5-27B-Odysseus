#!/usr/bin/env python3
"""Local rollout generator, logprob proxy, and deterministic scorer for Stage B RL.

Runs multi-turn training tasks (strictly from the train split, never val/test/eval)
through Odysseus over HTTP against laptop llama-server serving c5_v2_r8_ep1_s1337 @ 0.50.
A local transparent HTTP proxy injects temperature=0.65 and logprobs=True on every
/v1/chat/completions call, recording exact prompt payloads and per-token (id, token, logprob)
directly from llama-server without modifying Odysseus source code.
"""

from __future__ import annotations

import argparse
import contextlib
import http.server
import json
import math
import socketserver
import statistics
import subprocess
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import httpx

sys.path.insert(0, "/home/josh/hillclimb/work/p1")
import cook_t1_rollouts as cook  # noqa: E402

LAPTOP_URL = "http://100.75.62.38:8080"
BASE_MODEL = r"models\Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf"
DEFAULT_LORA = r"loras\telemachus-27b-v2-r8-ep1-s1337-f16.gguf"
DEFAULT_SCALE = "0.5"


def ssh_win(cmd: str) -> str:
    return subprocess.check_output(["ssh", "windows", cmd], text=True, timeout=60).strip()


def start_laptop_server(lora_rel: str, scale: str) -> str:
    extra = f"--lora-scaled {lora_rel}:{scale}" if lora_rel else ""
    bat = (
        "@echo off\r\n"
        "cd /d D:\\llm\\bonsai\r\n"
        "if not exist logs mkdir logs\r\n"
        f"bin\\llama-server.exe -m {BASE_MODEL} {extra} -ngl 99 -fa on -c 65536 -np 1 -ub 64 "
        "-ctk q4_0 -ctv q4_0 --kv-mean-center models\\kv-mean-center-rot.gguf "
        "--host 0.0.0.0 --port 8080 --alias bonsai --jinja --reasoning-format deepseek "
        "--reasoning-effort medium --no-reasoning-preserve --min-p 0 --metrics >> logs\\server.log 2>&1\r\n"
    )
    subprocess.run(
        ["ssh", "windows", "schtasks /end /tn BonsaiServer & taskkill /IM llama-server.exe /F"],
        check=False,
        timeout=30,
    )
    time.sleep(2)
    subprocess.run(
        ["ssh", "windows", 'powershell -NoProfile -Command "$input | Set-Content -Encoding Ascii D:\\llm\\bonsai\\start.cmd"'],
        input=bat,
        text=True,
        check=True,
        timeout=30,
    )
    ssh_win("schtasks /run /tn BonsaiServer")
    deadline = time.monotonic() + 90
    with httpx.Client(timeout=10) as client:
        while time.monotonic() < deadline:
            try:
                r = client.get(f"{LAPTOP_URL}/health")
                if r.status_code == 200 and r.json().get("status") == "ok":
                    return ssh_win("nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader")
            except Exception:
                pass
            time.sleep(2)
    tail = ssh_win('powershell -NoProfile -Command "Get-Content D:\\llm\\bonsai\\logs\\server.log -Tail 25"')
    raise RuntimeError(f"llama-server failed to become healthy for {lora_rel}:{scale}. Tail:\n{tail}")


def restore_heretic() -> None:
    subprocess.run(
        [
            "ssh",
            "windows",
            r"schtasks /end /tn BonsaiServer & taskkill /IM llama-server.exe /F & copy /Y D:\llm\bonsai\start.cmd.heretic.bak D:\llm\bonsai\start.cmd",
        ],
        check=False,
        timeout=30,
    )
    time.sleep(2)
    subprocess.run(["ssh", "windows", "schtasks /run /tn BonsaiServer"], check=False, timeout=30)


class LogprobProxyState:
    def __init__(self, upstream: str, temperature: float) -> None:
        self.upstream = upstream.rstrip("/")
        self.temperature = temperature
        self.lock = threading.Lock()
        self.calls: list[dict[str, Any]] = []

    def reset_calls(self) -> None:
        with self.lock:
            self.calls = []

    def pop_calls(self) -> list[dict[str, Any]]:
        with self.lock:
            out = list(self.calls)
            self.calls = []
            return out

    def append_call(self, rec: dict[str, Any]) -> None:
        with self.lock:
            self.calls.append(rec)


def make_proxy_handler(state: LogprobProxyState):
    class ProxyHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _forward_simple(self, method: str) -> None:
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = self.rfile.read(length) if length > 0 else None
            url = f"{state.upstream}{self.path}"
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
            payload["temperature"] = state.temperature
            payload["logprobs"] = True
            payload["top_logprobs"] = 1
            payload.pop("seed", None)

            url = f"{state.upstream}{self.path}"
            headers = {"Content-Type": "application/json", "Accept": "text/event-stream" if orig_stream else "application/json"}
            t0 = time.monotonic()

            if not orig_stream:
                with httpx.Client(timeout=300) as client:
                    r = client.post(url, json=payload, headers=headers)
                resp_json = r.json()
                tokens: list[dict[str, Any]] = []
                choice = (resp_json.get("choices") or [{}])[0]
                lp = choice.get("logprobs") or {}
                for item in lp.get("content") or []:
                    tokens.append({
                        "id": int(item["id"]),
                        "token": item.get("token", ""),
                        "logprob": float(item["logprob"]),
                    })
                state.append_call({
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
                    "assistant_message": choice.get("message"),
                    "tokens": tokens,
                    "usage": resp_json.get("usage"),
                })
                if "logprobs" in choice:
                    choice["logprobs"] = None
                out = json.dumps(resp_json).encode("utf-8")
                self.send_response(r.status_code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(out)
                return

            # Streaming path
            tokens = []
            finish_reason = None
            usage = None
            content_parts: list[str] = []
            reasoning_parts: list[str] = []
            tool_calls_acc: dict[int, dict[str, Any]] = {}

            try:
                with httpx.Client(timeout=300) as client:
                    with client.stream("POST", url, json=payload, headers=headers) as r:
                        self.send_response(r.status_code)
                        self.send_header("Content-Type", r.headers.get("content-type", "text/event-stream"))
                        self.send_header("Cache-Control", "no-cache")
                        self.send_header("Connection", "close")
                        self.end_headers()
                        for line in r.iter_lines():
                            if not line:
                                self.wfile.write(b"\n")
                                self.wfile.flush()
                                continue
                            if line.startswith("data: "):
                                data_str = line[6:]
                                if data_str == "[DONE]":
                                    self.wfile.write(b"data: [DONE]\n\n")
                                    self.wfile.flush()
                                    continue
                                try:
                                    ev = json.loads(data_str)
                                except json.JSONDecodeError:
                                    self.wfile.write((line + "\n").encode("utf-8"))
                                    self.wfile.flush()
                                    continue
                                if ev.get("usage"):
                                    usage = ev["usage"]
                                choices = ev.get("choices") or []
                                if choices:
                                    c0 = choices[0]
                                    if c0.get("finish_reason"):
                                        finish_reason = c0["finish_reason"]
                                    lp = c0.get("logprobs")
                                    if isinstance(lp, dict) and lp.get("content"):
                                        for item in lp["content"]:
                                            tokens.append({
                                                "id": int(item["id"]),
                                                "token": item.get("token", ""),
                                                "logprob": float(item["logprob"]),
                                            })
                                        c0["logprobs"] = None
                                    delta = c0.get("delta") or {}
                                    if isinstance(delta.get("content"), str):
                                        content_parts.append(delta["content"])
                                    if isinstance(delta.get("reasoning_content"), str):
                                        reasoning_parts.append(delta["reasoning_content"])
                                    for tc in delta.get("tool_calls") or []:
                                        idx = int(tc.get("index", 0))
                                        slot = tool_calls_acc.setdefault(
                                            idx,
                                            {"id": tc.get("id") or f"call_{idx}", "type": "function", "function": {"name": "", "arguments": ""}},
                                        )
                                        if tc.get("id"):
                                            slot["id"] = tc["id"]
                                        fn = tc.get("function") or {}
                                        if fn.get("name"):
                                            slot["function"]["name"] += fn["name"]
                                        if fn.get("arguments"):
                                            slot["function"]["arguments"] += fn["arguments"]
                                out_line = "data: " + json.dumps(ev, separators=(",", ":")) + "\n"
                                self.wfile.write(out_line.encode("utf-8"))
                                self.wfile.flush()
                            else:
                                self.wfile.write((line + "\n").encode("utf-8"))
                                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                assistant_msg: dict[str, Any] = {
                    "role": "assistant",
                    "content": "".join(content_parts),
                }
                if reasoning_parts:
                    assistant_msg["reasoning_content"] = "".join(reasoning_parts)
                if tool_calls_acc:
                    assistant_msg["tool_calls"] = [tool_calls_acc[i] for i in sorted(tool_calls_acc)]
                state.append_call({
                    "elapsed_s": round(time.monotonic() - t0, 3),
                    "request": {
                        "model": payload.get("model"),
                        "temperature": payload.get("temperature"),
                        "max_tokens": payload.get("max_tokens"),
                        "tools": payload.get("tools") or [],
                        "messages": payload.get("messages") or [],
                        "chat_template_kwargs": payload.get("chat_template_kwargs"),
                    },
                    "finish_reason": finish_reason,
                    "assistant_message": assistant_msg,
                    "tokens": tokens,
                    "usage": usage,
                })

    return ProxyHandler


class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def score_rollout(
    task: dict[str, Any],
    turn_results: list[dict[str, Any]],
    seeded_ids: list[str],
) -> dict[str, Any]:
    """Deterministic verifiable reward for multi-turn Odysseus rollouts."""
    reasons = cook.verify_episode(task, turn_results, seeded_ids)
    all_tool_output_text = " ".join(seeded_ids)

    reward = 0.0
    total_calls = 0
    extra_calls = 0
    timeouts = 0
    invented_ids = 0
    think_leaks = 0
    exact_arg_turns = 0
    passed_turns = 0
    per_turn: list[dict[str, Any]] = []

    for idx, (spec, res) in enumerate(zip(task["turns"], turn_results)):
        t_reward = 0.0
        t_flags: list[str] = []

        if res["exception"]:
            if "Timeout" in str(res["exception"]):
                timeouts += 1
                t_flags.append("timeout")
                t_reward -= 1.5
            else:
                t_flags.append("exception")
                t_reward -= 1.5
        if res["errors"]:
            t_flags.append("stream_error")
            t_reward -= 1.0

        ans = res["final_response"]
        ans_lower = ans.lower()
        if not ans:
            t_flags.append("empty_response")
            t_reward -= 1.0
        if "unsupported execution claims were omitted" in ans_lower or "the task is incomplete: required artifacts" in ans_lower:
            t_flags.append("odysseus_banner")
            t_reward -= 0.5
        if cook.LEAK_RE.search(ans):
            think_leaks += 1
            t_flags.append("think_leak")
            t_reward -= 2.0

        executed_outputs = [
            o for o in res["tool_outputs"]
            if "Waiting for an exact user approval" not in str(o.get("output") or "")
        ]
        observed_names = [cook.normalize_tool(c.get("tool")) for c in res["tool_calls"] if c.get("tool")]
        for o in executed_outputs:
            tname = cook.normalize_tool(o.get("tool"))
            if tname and tname not in observed_names:
                observed_names.append(tname)

        exit_failures = 0
        for o in executed_outputs:
            all_tool_output_text += " " + str(o.get("output") or "")
            if o.get("exit_code") not in (0, None):
                exit_failures += 1

        expected = cook.expand_expected_tools(spec.get("expected_tools") or [])
        forbidden = cook.expand_expected_tools(spec.get("forbidden_tools") or [])
        max_calls = int(spec.get("max_tool_calls", 1))
        effective_calls = len(executed_outputs) if executed_outputs else len(observed_names)
        total_calls += effective_calls

        tool_ok = False
        if not expected:
            disallowed = [n for n in observed_names if not (task.get("difficulty") == "ambiguous_clarify" and n == "ask_user")]
            if not disallowed:
                tool_ok = True
                t_reward += 0.5
            else:
                t_flags.append("unexpected_tool")
                t_reward -= 0.75
        else:
            if any(n in expected for n in observed_names) and not any(n in forbidden for n in observed_names):
                tool_ok = True
                t_reward += 0.5
            else:
                t_flags.append("wrong_or_missing_tool")
                t_reward -= 0.75

            if exit_failures == 0 and effective_calls > 0:
                t_reward += 0.25
            elif exit_failures > 0:
                t_flags.append(f"tool_exit_err:{exit_failures}")
                t_reward -= 0.5 * exit_failures

            over = max(0, effective_calls - max_calls)
            if over > 0:
                extra_calls += over
                t_flags.append(f"extra_calls:{over}")
                t_reward -= 0.35 * over

        # Exact action + rubric evidence check
        arg_ok = tool_ok and exit_failures == 0
        expected_actions = [a.lower() for a in (spec.get("expected_action_any") or [])]
        if expected_actions:
            cmd_blob = " ".join(str(c.get("command") or "") for c in res["tool_calls"]).lower()
            if not any(act in cmd_blob for act in expected_actions):
                arg_ok = False
                t_flags.append("missing_expected_action")
        must_any = spec.get("must_contain_any") or []
        if must_any:
            evidence_blob = " ".join([
                ans,
                " ".join(str(c.get("command") or "") for c in res["tool_calls"]),
                " ".join(str(o.get("output") or "") for o in executed_outputs),
            ]).lower()
            if not any(sub.lower() in evidence_blob for sub in must_any):
                arg_ok = False
                t_flags.append("missing_rubric_evidence")
        for fsub in spec.get("must_not_contain") or []:
            if fsub in ans:
                arg_ok = False
                t_flags.append("forbidden_substr")

        if arg_ok:
            exact_arg_turns += 1
            t_reward += 0.5
        else:
            t_reward -= 0.25

        # Invented ID guard
        for match in cook.ANCHOR_ID_RE.finditer(ans):
            ref_id = match.group(1)
            short_prefix = ref_id[:8] if len(ref_id) >= 8 else ""
            if ref_id not in all_tool_output_text and (not short_prefix or short_prefix not in all_tool_output_text):
                invented_ids += 1
                t_flags.append(f"invented_id:{ref_id}")
                t_reward -= 1.5

        if not t_flags and not res["exception"] and not res["errors"]:
            passed_turns += 1

        reward += t_reward
        per_turn.append({
            "turn": idx + 1,
            "effective_calls": effective_calls,
            "max_calls": max_calls,
            "tool_ok": tool_ok,
            "arg_ok": arg_ok,
            "turn_reward": round(t_reward, 4),
            "flags": t_flags,
        })

    # Episode completion bonus: +1.0 for clean strict 1-call pass, +0.5 for lenient verify_episode pass
    passed_lenient = len(reasons) == 0 and len(turn_results) == len(task["turns"])
    passed_strict = passed_lenient and extra_calls == 0 and exact_arg_turns == len(task["turns"]) and think_leaks == 0 and invented_ids == 0 and timeouts == 0
    if passed_strict:
        reward += 1.0
    elif passed_lenient:
        reward += 0.5

    return {
        "reward": round(reward, 4),
        "passed_strict": passed_strict,
        "passed_lenient": passed_lenient,
        "passed_turns": passed_turns,
        "num_turns": len(task["turns"]),
        "exact_arg_turns": exact_arg_turns,
        "total_tool_calls": total_calls,
        "extra_tool_calls": extra_calls,
        "timeouts": timeouts,
        "invented_ids": invented_ids,
        "think_leaks": think_leaks,
        "verify_reasons": reasons,
        "per_turn": per_turn,
    }


def select_training_tasks(
    seed_bank_path: Path,
    train_path: Path,
    val_path: Path,
    test_path: Path,
    num_tasks: int,
    include_unverified_train: bool = False,
) -> list[dict[str, Any]]:
    seeds = [json.loads(l) for l in seed_bank_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    train_ids = {json.loads(l)["task_id"] for l in train_path.read_text(encoding="utf-8").splitlines() if l.strip()}
    val_ids = {json.loads(l)["task_id"] for l in val_path.read_text(encoding="utf-8").splitlines() if l.strip()}
    test_ids = {json.loads(l)["task_id"] for l in test_path.read_text(encoding="utf-8").splitlines() if l.strip()}
    held_out = val_ids | test_ids

    candidates = []
    for s in seeds:
        tid = s["task_id"]
        if tid in held_out:
            continue
        if len(s.get("turns") or []) < 2:
            continue
        if not include_unverified_train and tid not in train_ids:
            continue
        candidates.append(s)

    # Balanced round-robin across families (notes, calendar, memory, email, skills, documents)
    by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in candidates:
        by_fam[c["family"]].append(c)
    fam_order = ["notes", "calendar", "memory", "email", "skills", "documents"]
    selected: list[dict[str, Any]] = []
    while len(selected) < num_tasks:
        progressed = False
        for fam in fam_order:
            if by_fam[fam] and len(selected) < num_tasks:
                selected.append(by_fam[fam].pop(0))
                progressed = True
        if not progressed:
            break
    assert all(t["task_id"] not in held_out for t in selected), "LEAK: held-out task selected!"
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-tasks", type=int, default=12)
    parser.add_argument("--rollouts-per-task", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.65)
    parser.add_argument("--turn-timeout", type=float, default=120.0)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--proxy-port", type=int, default=18080)
    parser.add_argument("--lora-rel", default=DEFAULT_LORA)
    parser.add_argument("--scale", default=DEFAULT_SCALE)
    parser.add_argument("--skip-server-start", action="store_true")
    parser.add_argument("--no-restore", action="store_true")
    parser.add_argument("--include-unverified-train", action="store_true")
    parser.add_argument("--out-jsonl", type=Path, default=Path("/home/josh/hillclimb/runs/rl/pilot_rollouts.jsonl"))
    parser.add_argument("--summary-out", type=Path, default=Path("/home/josh/hillclimb/runs/rl/pilot_summary.json"))
    args = parser.parse_args()

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    tasks = select_training_tasks(
        Path("/home/josh/hillclimb/data/seed_bank.jsonl"),
        Path("/home/josh/hillclimb/data/telemachus-sft-train.jsonl"),
        Path("/home/josh/hillclimb/data/telemachus-sft-val.jsonl"),
        Path("/home/josh/hillclimb/data/telemachus-sft-test.jsonl"),
        num_tasks=args.num_tasks,
        include_unverified_train=args.include_unverified_train,
    )
    print(json.dumps({
        "selected_tasks": len(tasks),
        "families": {f: sum(1 for t in tasks if t["family"] == f) for f in sorted({t["family"] for t in tasks})},
        "rollouts_per_task": args.rollouts_per_task,
        "temperature": args.temperature,
    }), flush=True)

    # Resumability: load already completed (task_id, rollout_idx) pairs
    done_pairs: set[tuple[str, int]] = set()
    existing_records: list[dict[str, Any]] = []
    if args.out_jsonl.exists():
        for line in args.out_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            done_pairs.add((rec["task_id"], int(rec["rollout_idx"])))
            existing_records.append(rec)

    if not args.skip_server_start:
        vram = start_laptop_server(args.lora_rel, args.scale)
        print(f"[server] started {args.lora_rel}:{args.scale} vram={vram}", flush=True)

    proxy_log_host = Path("/home/josh/hillclimb/odysseus/data/_rl_proxy_calls.jsonl")
    proxy_script_host = Path("/home/josh/hillclimb/odysseus/data/_rl_proxy.py")
    proxy_script_host.write_bytes(Path("/home/josh/hillclimb/work/rl/container_proxy.py").read_bytes())
    proxy_log_host.write_text("", encoding="utf-8")

    subprocess.run(
        ["docker", "compose", "exec", "-T", "odysseus", "pkill", "-f", "_rl_proxy.py"],
        cwd="/home/josh/hillclimb/odysseus",
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    proxy_proc = subprocess.Popen(
        [
            "docker", "compose", "exec", "-T", "odysseus",
            "python", "/app/data/_rl_proxy.py",
            "--port", str(args.proxy_port),
            "--upstream", LAPTOP_URL,
            "--temperature", str(args.temperature),
            "--log-file", "/app/data/_rl_proxy_calls.jsonl",
        ],
        cwd="/home/josh/hillclimb/odysseus",
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    assert proxy_proc.stdout is not None
    ready_line = proxy_proc.stdout.readline().strip()
    if "PROXY_READY" not in ready_line:
        proxy_proc.terminate()
        raise RuntimeError(f"Container proxy failed to start: {ready_line}")
    print(f"[proxy] {ready_line} -> {LAPTOP_URL} (temp={args.temperature})", flush=True)

    env_vals = cook.parse_env_file(Path("/home/josh/hillclimb/odysseus/.env"))
    user = env_vals.get("ODYSSEUS_ADMIN_USER", "admin")
    pw = env_vals.get("ODYSSEUS_ADMIN_PASSWORD", "")
    base = "http://127.0.0.1:7011"
    proxy_ep_url = f"http://127.0.0.1:{args.proxy_port}/v1"
    temp_ep_id: str | None = None

    def pop_proxy_calls() -> list[dict[str, Any]]:
        if not proxy_log_host.exists():
            return []
        text = proxy_log_host.read_text(encoding="utf-8")
        proxy_log_host.write_text("", encoding="utf-8")
        return [json.loads(l) for l in text.splitlines() if l.strip()]

    try:
        with httpx.Client(timeout=60) as client:
            client.post(f"{base}/api/auth/login", json={"username": user, "password": pw, "remember": True}).raise_for_status()
            with contextlib.suppress(Exception):
                client.post(f"{base}/api/auth/settings", json={"tool_approval_mode": "off"}, timeout=15)

            # Reuse or create temporary RL-Logprob-Proxy endpoint
            eps = client.get(f"{base}/api/model-endpoints", timeout=20).json()
            for ep in eps:
                if ep.get("name") == "RL-Logprob-Proxy":
                    if ep.get("base_url") != proxy_ep_url:
                        with contextlib.suppress(Exception):
                            client.delete(f"{base}/api/model-endpoints/{ep['id']}", timeout=15)
                    else:
                        temp_ep_id = str(ep["id"])
                    break
            if not temp_ep_id:
                r = client.post(
                    f"{base}/api/model-endpoints",
                    data={"name": "RL-Logprob-Proxy", "base_url": proxy_ep_url, "supports_tools": "true"},
                    timeout=30,
                )
                r.raise_for_status()
                temp_ep_id = str(r.json()["id"])
            print(f"[odysseus] using proxy endpoint id={temp_ep_id} url={proxy_ep_url}", flush=True)

            total_planned = len(tasks) * args.rollouts_per_task
            done_count = len(done_pairs)

            for t_idx, task in enumerate(tasks, 1):
                for r_idx in range(args.rollouts_per_task):
                    if (task["task_id"], r_idx) in done_pairs:
                        continue
                    t0 = time.monotonic()
                    cook.wait_for_llm_idle(client, LAPTOP_URL, max_wait=90.0)
                    pop_proxy_calls()

                    with cook.task_fixtures(
                        client, base, Path("/home/josh/hillclimb/odysseus/data"), task.get("fixture_setup") or {}
                    ) as seeded_ids:
                        create = client.post(
                            f"{base}/api/session",
                            data={
                                "name": f"[rl-pilot] {task['task_id']} r{r_idx}",
                                "endpoint_url": proxy_ep_url,
                                "endpoint_id": temp_ep_id,
                                "model": "bonsai",
                                "skip_validation": "true",
                                "rag": "false",
                            },
                            timeout=30,
                        )
                        create.raise_for_status()
                        session_id = create.json()["id"]
                        client.post(
                            f"{base}/api/session/{session_id}/generation-settings",
                            json={"max_tokens_override": args.max_tokens},
                            timeout=15,
                        ).raise_for_status()

                        turn_results: list[dict[str, Any]] = []
                        try:
                            for turn_spec in task["turns"]:
                                turn_expected = cook.expand_expected_tools(turn_spec.get("expected_tools") or [])
                                want_web = (task["family"] == "search_browser") or bool(turn_expected & cook.FAMILY_TOOL_MAP["search"])
                                res = cook.run_turn(
                                    client,
                                    base,
                                    session_id,
                                    temp_ep_id,
                                    proxy_ep_url,
                                    "bonsai",
                                    turn_spec["prompt"],
                                    args.turn_timeout,
                                    allow_web_search=want_web,
                                )
                                turn_results.append(res)
                                if res["exception"] or res["errors"]:
                                    with contextlib.suppress(Exception):
                                        client.post(f"{base}/api/chat/stop/{session_id}", timeout=10)
                                    cook.wait_for_llm_idle(client, LAPTOP_URL, max_wait=90.0)
                                    break
                        finally:
                            with contextlib.suppress(Exception):
                                client.post(f"{base}/api/chat/stop/{session_id}", timeout=10)
                            with contextlib.suppress(Exception):
                                client.delete(f"{base}/api/session/{session_id}", timeout=15)
                            cook.wait_for_llm_idle(client, LAPTOP_URL, max_wait=90.0)

                    llm_calls = pop_proxy_calls()
                    score = score_rollout(task, turn_results, seeded_ids)
                    total_lp_tokens = sum(len(c.get("tokens") or []) for c in llm_calls)

                    rec = {
                        "task_id": task["task_id"],
                        "family": task["family"],
                        "rollout_idx": r_idx,
                        "lora": args.lora_rel,
                        "scale": args.scale,
                        "temperature": args.temperature,
                        "elapsed_s": round(time.monotonic() - t0, 2),
                        "score": score,
                        "num_llm_calls": len(llm_calls),
                        "total_lp_tokens": total_lp_tokens,
                        "llm_calls": llm_calls,
                    }
                    with args.out_jsonl.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    existing_records.append(rec)
                    done_count += 1
                    print(
                        json.dumps({
                            "progress": f"{done_count}/{total_planned}",
                            "task_id": task["task_id"],
                            "family": task["family"],
                            "r": r_idx,
                            "reward": score["reward"],
                            "strict": score["passed_strict"],
                            "lenient": score["passed_lenient"],
                            "calls": score["total_tool_calls"],
                            "extra": score["extra_tool_calls"],
                            "llm_calls": len(llm_calls),
                            "lp_toks": total_lp_tokens,
                            "s": rec["elapsed_s"],
                        }),
                        flush=True,
                    )

            with contextlib.suppress(Exception):
                client.post(f"{base}/api/auth/settings", json={"tool_approval_mode": "ask"}, timeout=15)
            if temp_ep_id:
                with contextlib.suppress(Exception):
                    client.delete(f"{base}/api/model-endpoints/{temp_ep_id}", timeout=15)
    finally:
        proxy_proc.terminate()
        with contextlib.suppress(Exception):
            proxy_proc.wait(timeout=5)
        subprocess.run(
            ["docker", "compose", "exec", "-T", "odysseus", "pkill", "-f", "_rl_proxy.py"],
            cwd="/home/josh/hillclimb/odysseus",
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        with contextlib.suppress(FileNotFoundError):
            proxy_script_host.unlink()
        with contextlib.suppress(FileNotFoundError):
            proxy_log_host.unlink()
        if not args.no_restore and not args.skip_server_start:
            print("[server] restoring Heretic BonsaiServer...", flush=True)
            restore_heretic()

    # Compute variance summary across task groups
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in existing_records:
        by_task[r["task_id"]].append(r)

    groups = []
    nonzero_var_groups = 0
    for tid, recs in sorted(by_task.items()):
        rewards = [float(r["score"]["reward"]) for r in recs]
        calls = [int(r["score"]["total_tool_calls"]) for r in recs]
        strict = sum(1 for r in recs if r["score"]["passed_strict"])
        lenient = sum(1 for r in recs if r["score"]["passed_lenient"])
        std = statistics.pstdev(rewards) if len(rewards) > 1 else 0.0
        if std > 1e-6:
            nonzero_var_groups += 1
        groups.append({
            "task_id": tid,
            "family": recs[0]["family"],
            "n": len(recs),
            "reward_mean": round(statistics.mean(rewards), 4),
            "reward_std": round(std, 4),
            "reward_min": min(rewards),
            "reward_max": max(rewards),
            "strict_pass": f"{strict}/{len(recs)}",
            "lenient_pass": f"{lenient}/{len(recs)}",
            "tool_calls": calls,
        })

    all_rewards = [float(r["score"]["reward"]) for r in existing_records]
    summary = {
        "total_rollouts": len(existing_records),
        "num_tasks": len(by_task),
        "nonzero_variance_groups": nonzero_var_groups,
        "nonzero_variance_rate": round(nonzero_var_groups / max(1, len(by_task)), 4),
        "overall_reward_mean": round(statistics.mean(all_rewards), 4) if all_rewards else 0.0,
        "overall_reward_std": round(statistics.pstdev(all_rewards), 4) if len(all_rewards) > 1 else 0.0,
        "strict_pass_total": sum(1 for r in existing_records if r["score"]["passed_strict"]),
        "lenient_pass_total": sum(1 for r in existing_records if r["score"]["passed_lenient"]),
        "timeouts_total": sum(int(r["score"]["timeouts"]) for r in existing_records),
        "think_leaks_total": sum(int(r["score"]["think_leaks"]) for r in existing_records),
        "invented_ids_total": sum(int(r["score"]["invented_ids"]) for r in existing_records),
        "total_lp_tokens_captured": sum(int(r["total_lp_tokens"]) for r in existing_records),
        "groups": groups,
    }
    args.summary_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n=== ROLLOUT VARIANCE SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
