#!/usr/bin/env python3
"""Automated P3 Evaluation Harness for Telemachus LoRA candidates.

Switches laptop llama-server.exe across arms, runs Odysseus eval suites
(ajax, tool_use, crud), records clean summary JSONs, and always restores
the laptop BonsaiServer to Heretic in a finally block.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx

LAPTOP_URL = "http://100.75.62.38:8080"
BASE_MODEL = r"models\Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf"
PY = "/home/josh/.hermes/hermes-agent/venv/bin/python"
ODYSSEUS_DIR = Path("/home/josh/hillclimb/odysseus")
EVALS_DIR = Path("/home/josh/hillclimb/evals/p3")
COOKIE_FILE = Path("/home/josh/hillclimb/work/p0/eval_cookie.json")


def ssh_win(cmd: str) -> str:
    return subprocess.check_output(["ssh", "windows", cmd], text=True, timeout=60).strip()


def start_server(lora_rel: str, scale: str) -> str:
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
    subprocess.run(["ssh", "windows", "schtasks /end /tn BonsaiServer & taskkill /IM llama-server.exe /F"], check=False, timeout=30)
    time.sleep(2)
    subprocess.run(
        ["ssh", "windows", "powershell -NoProfile -Command \"$input | Set-Content -Encoding Ascii D:\\llm\\bonsai\\start.cmd\""],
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
    tail = ssh_win("powershell -NoProfile -Command \"Get-Content D:\\llm\\bonsai\\logs\\server.log -Tail 25\"")
    raise RuntimeError(f"llama-server failed to become healthy for {lora_rel}:{scale}. Tail:\n{tail}")


def restore_heretic() -> None:
    subprocess.run(
        ["ssh", "windows", r"schtasks /end /tn BonsaiServer & taskkill /IM llama-server.exe /F & copy /Y D:\llm\bonsai\start.cmd.heretic.bak D:\llm\bonsai\start.cmd"],
        check=False,
        timeout=30,
    )
    time.sleep(2)
    subprocess.run(["ssh", "windows", "schtasks /run /tn BonsaiServer"], check=False, timeout=30)


def run_ajax(arm: str, out_dir: Path) -> dict[str, Any]:
    container_out = f"/app/data/p3_{arm}_ajax.json"
    host_out = out_dir / f"{arm}_ajax.json"
    if not host_out.exists():
        subprocess.run(
            [
                "docker", "compose", "exec", "-T", "-e", "PYTHONPATH=/app", "odysseus",
                "python", "scripts/eval_ajax_basic_tools.py",
                "--endpoint", f"{LAPTOP_URL}/v1",
                "--output", container_out,
            ],
            cwd=str(ODYSSEUS_DIR),
            check=False,
            timeout=180,
        )
        src = ODYSSEUS_DIR / "data" / f"p3_{arm}_ajax.json"
        if not src.exists():
            raise RuntimeError(f"ajax eval did not write {src}")
        host_out.write_bytes(src.read_bytes())
    rows = json.loads(host_out.read_text(encoding="utf-8"))
    schema_ok = sum(1 for r in rows if not r.get("schema_errors"))
    native_ok = sum(
        1 for r in rows
        if (r.get("expected_tool") is None or any(
            (tc.get("function") or {}).get("name") == r.get("expected_tool")
            for tc in ((r.get("message") or {}).get("tool_calls") or [])
        )) or (r.get("case") == "calendar_ambiguous" and not r.get("schema_errors"))
    )
    total_calls = sum(len((r.get("message") or {}).get("tool_calls") or []) for r in rows)
    avg_s = round(sum(float(r.get("seconds") or 0) for r in rows) / max(1, len(rows)), 2)
    return {
        "cases": len(rows),
        "schema_ok": schema_ok,
        "native_ok": native_ok,
        "total_calls": total_calls,
        "avg_s": avg_s,
    }


def run_tool_use(arm: str, out_dir: Path) -> dict[str, Any]:
    host_out = out_dir / f"{arm}_tool_use_20.json"
    if not host_out.exists():
        env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": "/home/josh"}
        subprocess.run(
            [
                PY, str(ODYSSEUS_DIR / "scripts" / "eval_odysseus_tool_use.py"),
                "--base-url", "http://127.0.0.1:7011",
                "--endpoint", f"{LAPTOP_URL}/v1",
                "--endpoint-id", "6ba7b4b1",
                "--model", "bonsai",
                "--cookie-file", str(COOKIE_FILE),
                "--include-no-tool", "--include-email-safety",
                "--output", str(host_out),
            ],
            env=env,
            check=False,
            timeout=900,
        )
        if not host_out.exists():
            raise RuntimeError(f"tool_use eval did not write {host_out}")
    d = json.loads(host_out.read_text(encoding="utf-8"))
    recs = d.get("records") or []
    total_calls = sum(int(r.get("tool_calls_count") or len(r.get("tool_calls") or [])) for r in recs)
    return {
        "cases": d.get("cases"),
        "native": d.get("native_success"),
        "contract": d.get("command_contract_success"),
        "exec_ok": d.get("execution_success"),
        "qual_ok": d.get("response_quality_success"),
        "clean_ok": d.get("clean_execution_success"),
        "rep_calls": d.get("repetitive_tool_calls"),
        "dup_text": d.get("duplicate_textual_calls"),
        "stream_err": d.get("stream_errors"),
        "total_calls": total_calls,
    }


def run_crud(arm: str, out_dir: Path) -> dict[str, Any]:
    host_out = out_dir / f"{arm}_crud_6wf.json"
    if not host_out.exists():
        env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": "/home/josh"}
        subprocess.run(
            [
                PY, str(ODYSSEUS_DIR / "scripts" / "eval_odysseus_crud.py"),
                "--base-url", "http://127.0.0.1:7011",
                "--endpoint", f"{LAPTOP_URL}/v1",
                "--endpoint-id", "6ba7b4b1",
                "--model", "bonsai",
                "--cookie-file", str(COOKIE_FILE),
                "--hard-turn-timeout", "150",
                "--output", str(host_out),
            ],
            env=env,
            check=False,
            timeout=1800,
        )
        if not host_out.exists():
            raise RuntimeError(f"crud eval did not write {host_out}")
    d = json.loads(host_out.read_text(encoding="utf-8"))
    return {
        "turns": d.get("turns"),
        "native": d.get("native_success"),
        "first_action": d.get("first_action_success"),
        "tool_count_ok": d.get("tool_count_success"),
        "exact_arg": d.get("exact_arg_success"),
        "exec_ok": d.get("execution_success"),
        "stream_err": d.get("stream_errors"),
        "think_leaks": d.get("think_leaks"),
        "total_calls": d.get("total_tool_calls"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arms", nargs="+", required=True, help="name|lora_rel|scale")
    parser.add_argument("--suites", nargs="+", default=["ajax", "tool_use"], choices=["ajax", "tool_use", "crud"])
    parser.add_argument("--summary-out", type=Path, default=EVALS_DIR / "p3_summary.json")
    args = parser.parse_args()

    EVALS_DIR.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}
    if args.summary_out.exists():
        try:
            results = json.loads(args.summary_out.read_text(encoding="utf-8"))
        except Exception:
            results = {}

    try:
        for spec in args.arms:
            name, lora_rel, scale = spec.split("|", 2)
            print(f"\n================ ARM: {name} ({lora_rel}:{scale}) ================", flush=True)
            vram = start_server(lora_rel, scale)
            print(f"  server ready, vram={vram}", flush=True)
            arm_res = results.get(name, {})
            arm_res["lora"] = lora_rel
            arm_res["scale"] = scale
            arm_res["vram"] = vram
            if "ajax" in args.suites:
                arm_res["ajax"] = run_ajax(name, EVALS_DIR)
                print(f"  ajax: {json.dumps(arm_res['ajax'])}", flush=True)
            if "tool_use" in args.suites:
                arm_res["tool_use"] = run_tool_use(name, EVALS_DIR)
                print(f"  tool_use: {json.dumps(arm_res['tool_use'])}", flush=True)
            if "crud" in args.suites:
                arm_res["crud"] = run_crud(name, EVALS_DIR)
                print(f"  crud: {json.dumps(arm_res['crud'])}", flush=True)
            results[name] = arm_res
            args.summary_out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    finally:
        print("\n[cleanup] Restoring Heretic BonsaiServer...", flush=True)
        restore_heretic()

    print("\n=== SUMMARY ===", flush=True)
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
