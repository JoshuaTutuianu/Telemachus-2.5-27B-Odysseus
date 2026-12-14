#!/usr/bin/env python3
"""Run scale-0 parity check and scale-0.5 load test for Telemachus GGUF LoRA on laptop llama-server."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import httpx

LAPTOP_URL = "http://100.75.62.38:8080"
BASE_MODEL = r"models\Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf"
LORA_REL = r"loras\telemachus-27b-r16-ep1-f16.gguf"
OUT_PATH = Path("/home/josh/hillclimb/runs/p2/parity_check.json")

PROMPT = [
    {"role": "system", "content": "You are a concise assistant."},
    {"role": "user", "content": "List three primary colors in one short sentence."},
]


def ssh_win(cmd: str) -> str:
    return subprocess.check_output(["ssh", "windows", cmd], text=True, timeout=60).strip()


def start_server(extra_args: str) -> None:
    bat = (
        "@echo off\r\n"
        "cd /d D:\\llm\\bonsai\r\n"
        "if not exist logs mkdir logs\r\n"
        f"bin\\llama-server.exe -m {BASE_MODEL} {extra_args} -ngl 99 -fa on -c 65536 -np 1 -ub 64 "
        "-ctk q4_0 -ctv q4_0 --kv-mean-center models\\kv-mean-center-rot.gguf "
        "--host 0.0.0.0 --port 8080 --alias bonsai --jinja --reasoning-format deepseek "
        "--reasoning-effort medium --no-reasoning-preserve --min-p 0 --metrics >> logs\\server.log 2>&1\r\n"
    )
    ssh_win("schtasks /end /tn BonsaiServer & taskkill /IM llama-server.exe /F")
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
                    return
            except Exception:
                pass
            time.sleep(2)
    tail = ssh_win("powershell -NoProfile -Command \"Get-Content D:\\llm\\bonsai\\logs\\server.log -Tail 25\"")
    raise RuntimeError(f"llama-server failed to become healthy. Log tail:\n{tail}")


def query_greedy() -> dict:
    with httpx.Client(timeout=60) as client:
        r = client.post(
            f"{LAPTOP_URL}/v1/chat/completions",
            json={
                "model": "bonsai",
                "messages": PROMPT,
                "temperature": 0.0,
                "top_p": 1.0,
                "seed": 42,
                "max_tokens": 64,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        r.raise_for_status()
        data = r.json()
        msg = data["choices"][0]["message"]
        timings = data.get("timings") or {}
        vram = ssh_win("nvidia-smi --query-gpu=memory.used,memory.free,memory.total --format=csv,noheader")
        return {
            "content": msg.get("content", ""),
            "predicted_per_second": round(float(timings.get("predicted_per_second") or 0.0), 2),
            "vram": vram,
        }


def restore_heretic() -> None:
    subprocess.run(
        ["ssh", "windows", r"schtasks /end /tn BonsaiServer & taskkill /IM llama-server.exe /F & copy /Y D:\llm\bonsai\start.cmd.heretic.bak D:\llm\bonsai\start.cmd"],
        check=False,
        timeout=30,
    )
    time.sleep(2)
    subprocess.run(["ssh", "windows", "schtasks /run /tn BonsaiServer"], check=False, timeout=30)


def main() -> None:
    result: dict = {}
    try:
        print("[1/3] Starting stock Bonsai 2.5...", flush=True)
        start_server("")
        result["stock"] = query_greedy()
        print("  stock:", json.dumps(result["stock"]), flush=True)

        print("[2/3] Starting Bonsai 2.5 + c2_r16_ep1 @ scale 0.0...", flush=True)
        start_server(f"--lora-scaled {LORA_REL}:0.0")
        result["lora_scale_0"] = query_greedy()
        print("  scale 0.0:", json.dumps(result["lora_scale_0"]), flush=True)

        result["scale_0_parity_exact"] = (result["stock"]["content"] == result["lora_scale_0"]["content"])
        print("  scale_0_parity_exact:", result["scale_0_parity_exact"], flush=True)

        print("[3/3] Starting Bonsai 2.5 + c2_r16_ep1 @ scale 0.5...", flush=True)
        start_server(f"--lora-scaled {LORA_REL}:0.5")
        result["lora_scale_0_5"] = query_greedy()
        print("  scale 0.5:", json.dumps(result["lora_scale_0_5"]), flush=True)
    finally:
        print("[cleanup] Restoring Heretic BonsaiServer...", flush=True)
        restore_heretic()

    OUT_PATH.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("Saved:", OUT_PATH, flush=True)


if __name__ == "__main__":
    main()
