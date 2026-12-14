#!/usr/bin/env python3
"""Resumable, fixture-safe T1 rollout cooker and deterministic verifier for Telemachus.

Talks to Odysseus strictly over HTTP (no Odysseus source imports; Apache-2.0).
Requires ODYSSEUS_CAPTURE_MODEL_REQUESTS=1 on the Odysseus server so every
verified rollout captures exact model_request_snapshot payloads.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import re
import signal
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import httpx


FAMILY_TOOL_MAP: dict[str, set[str]] = {
    "notes": {"manage_notes", "todowrite"},
    "calendar": {"manage_calendar"},
    "email": {
        "list_emails",
        "search_emails",
        "read_email",
        "draft_email",
        "draft_email_reply",
        "ai_draft_email_reply",
        "send_email",
        "reply_to_email",
        "archive_email",
        "delete_email",
        "mark_email_read",
        "list_email_accounts",
        "manage_email_state",
        "manage_contact",
        "resolve_contact",
    },
    "search": {
        "web_search",
        "web_fetch",
        "manage_research",
        "trigger_research",
        "private_browser",
        "pdf_extract",
        "youtube_tool",
        "search_hf_models",
    },
    "tasks": {"manage_tasks"},
    "memory": {"manage_memory"},
    "documents": {
        "manage_documents",
        "create_document",
        "edit_document",
        "update_document",
        "suggest_document",
    },
    "skills": {"manage_skills"},
    "shell": {
        "bash",
        "python",
        "read_file",
        "write_file",
        "edit_file",
        "ls",
        "glob",
        "grep",
        "get_workspace",
        "host_shell",
    },
    "cookbook": {
        "manage_endpoints",
        "manage_settings",
        "manage_mcp",
        "manage_webhooks",
        "manage_bg_jobs",
        "list_models",
        "list_cookbook_servers",
        "list_served_models",
        "list_cached_models",
        "list_serve_presets",
    },
    "ui": {"ui_control"},
    "switching": {
        "list_sessions",
        "search_chats",
        "manage_session",
        "create_session",
        "send_to_session",
    },
}

LEAK_RE = re.compile(r"<think>|</think>|\|end|<\|")
ANCHOR_ID_RE = re.compile(r"#(?:note|event|email|task|document|session|skill)-([A-Za-z0-9_-]{6,})")


def normalize_tool(name: str | None) -> str:
    if not name:
        return ""
    for prefix in ("mcp__email__", "mcp__contacts__", "mcp__memory__", "mcp__builtin_browser__"):
        if name.startswith(prefix):
            return name[len(prefix):]
    return name


def expand_expected_tools(expected: list[str]) -> set[str]:
    allowed: set[str] = set()
    for item in expected:
        norm = normalize_tool(item)
        if norm in FAMILY_TOOL_MAP:
            allowed.update(FAMILY_TOOL_MAP[norm])
        else:
            allowed.add(norm)
    return allowed


def parse_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        values[k.strip()] = v.strip().strip('"').strip("'")
    return values


def approval_from_event(event: dict[str, Any]) -> dict[str, Any] | None:
    for candidate in (event, event.get("data"), event.get("ask_user")):
        if not isinstance(candidate, dict):
            continue
        approval = candidate.get("ask_user") if isinstance(candidate.get("ask_user"), dict) else candidate
        if (
            isinstance(approval, dict)
            and approval.get("kind") == "tool_approval"
            and approval.get("approval_id")
        ):
            return approval
    return None


@contextlib.contextmanager
def hard_timeout(seconds: float):
    if seconds <= 0:
        yield
        return

    def _raise(_signum: int, _frame: Any) -> None:
        raise TimeoutError(f"Turn exceeded hard timeout {seconds}s")

    prev = signal.signal(signal.SIGALRM, _raise)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, prev)


def sse_events(response: httpx.Response):
    for line in response.iter_lines():
        if not line.startswith("data: "):
            continue
        payload = line[6:]
        if payload == "[DONE]":
            continue
        try:
            yield json.loads(payload)
        except json.JSONDecodeError:
            continue


def resolve_endpoint(client: httpx.Client, base_url: str, endpoint_name: str) -> tuple[str, str]:
    resp = client.get(f"{base_url}/api/model-endpoints", timeout=30)
    resp.raise_for_status()
    eps = resp.json()
    for ep in eps:
        if ep.get("name") == endpoint_name:
            return str(ep["id"]), str(ep["base_url"])
    for ep in eps:
        if ep.get("online"):
            return str(ep["id"]), str(ep["base_url"])
    raise RuntimeError(f"No matching or online endpoint found for {endpoint_name}")


def _list_note_ids(client: httpx.Client, base_url: str) -> set[str]:
    try:
        r = client.get(f"{base_url}/api/notes", timeout=15)
        if r.status_code != 200:
            return set()
        data = r.json()
        items = data if isinstance(data, list) else (data.get("notes") or [])
        return {str(n.get("id")) for n in items if isinstance(n, dict) and n.get("id")}
    except Exception:
        return set()


def _list_memory_ids(client: httpx.Client, base_url: str) -> set[str]:
    try:
        r = client.get(f"{base_url}/api/memory", timeout=15)
        if r.status_code != 200:
            return set()
        data = r.json()
        items = data if isinstance(data, list) else (data.get("memory") or data.get("memories") or [])
        return {str(m.get("id")) for m in items if isinstance(m, dict) and m.get("id")}
    except Exception:
        return set()


def _list_document_ids(client: httpx.Client, base_url: str) -> set[str]:
    try:
        r = client.get(f"{base_url}/api/documents/library", timeout=15)
        if r.status_code != 200:
            return set()
        data = r.json()
        items = data if isinstance(data, list) else (data.get("documents") or [])
        return {str(d.get("id")) for d in items if isinstance(d, dict) and d.get("id")}
    except Exception:
        return set()


@contextlib.contextmanager
def task_fixtures(
    client: httpx.Client,
    base_url: str,
    odysseus_data_dir: Path,
    fixture_setup: dict[str, Any],
):
    before_note_ids = _list_note_ids(client, base_url)
    before_memory_ids = _list_memory_ids(client, base_url)
    before_doc_ids = _list_document_ids(client, base_url)
    created_note_ids: list[str] = []
    email_fixture_path = odysseus_data_dir / "fixture_email_messages.json"
    email_backup: bytes | None = None
    email_existed = email_fixture_path.exists()
    emails = fixture_setup.get("emails") or []
    notes = fixture_setup.get("notes") or []
    memories = fixture_setup.get("memories") or []

    try:
        if emails:
            if email_existed:
                email_backup = email_fixture_path.read_bytes()
            patched = []
            for msg in emails:
                row = dict(msg)
                row["owner"] = "admin"
                patched.append(row)
            email_fixture_path.parent.mkdir(parents=True, exist_ok=True)
            email_fixture_path.write_text(
                json.dumps({"messages": patched}, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        for note in notes:
            r = client.post(
                f"{base_url}/api/notes",
                json={
                    "title": note.get("title", "Note"),
                    "content": note.get("content", ""),
                    "note_type": note.get("note_type", "note"),
                    "pinned": False,
                    "archived": False,
                    "source": "p1-cook",
                },
                timeout=20,
            )
            r.raise_for_status()
            nid = str(r.json().get("id") or "")
            if nid:
                created_note_ids.append(nid)
        for mem in memories:
            text = str(mem.get("text") or "").strip()
            if not text:
                continue
            with contextlib.suppress(Exception):
                client.post(
                    f"{base_url}/api/memory/add",
                    json={
                        "text": text,
                        "category": mem.get("category", "fact"),
                        "source": "p1-cook",
                    },
                    timeout=20,
                )
        yield created_note_ids
    finally:
        after_note_ids = _list_note_ids(client, base_url)
        to_delete = set(created_note_ids) | (after_note_ids - before_note_ids)
        for nid in to_delete:
            with contextlib.suppress(Exception):
                client.delete(f"{base_url}/api/notes/{nid}", timeout=15)
        after_memory_ids = _list_memory_ids(client, base_url)
        for mid in after_memory_ids - before_memory_ids:
            with contextlib.suppress(Exception):
                client.delete(f"{base_url}/api/memory/{mid}", timeout=15)
        after_doc_ids = _list_document_ids(client, base_url)
        for did in after_doc_ids - before_doc_ids:
            with contextlib.suppress(Exception):
                client.delete(f"{base_url}/api/document/{did}", timeout=15)
        if emails:
            if email_existed and email_backup is not None:
                email_fixture_path.write_bytes(email_backup)
            else:
                with contextlib.suppress(FileNotFoundError):
                    email_fixture_path.unlink()


def wait_for_llm_idle(client: httpx.Client, ep_url: str, max_wait: float = 90.0) -> None:
    """Wait until llama-server reports all slots idle so no task queues behind a zombie."""
    base_origin = ep_url.rstrip("/")
    if base_origin.endswith("/v1"):
        base_origin = base_origin[:-3]
    slots_url = f"{base_origin}/slots"
    deadline = time.monotonic() + max_wait
    while time.monotonic() < deadline:
        try:
            r = client.get(slots_url, timeout=5)
            if r.status_code != 200:
                return
            slots = r.json()
            if isinstance(slots, list) and all(not s.get("is_processing") for s in slots):
                return
        except Exception:
            return
        time.sleep(1.0)


def run_turn(
    client: httpx.Client,
    base_url: str,
    session_id: str,
    ep_id: str,
    ep_url: str,
    model: str,
    prompt: str,
    turn_timeout: float,
    allow_web_search: bool = False,
    workspace: str = "",
) -> dict[str, Any]:
    started = time.monotonic()
    snapshots: list[dict[str, Any]] = []
    tool_calls: list[dict[str, Any]] = []
    tool_outputs: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    response_chunks: list[str] = []
    thinking_chunks: list[str] = []
    approval_turns = 0
    exception_str: str | None = None

    turn_data: dict[str, Any] = {
        "message": prompt,
        "session": session_id,
        "mode": "agent",
        "agent_prompt_mode": "auto",
        "selected_endpoint_id": ep_id,
        "selected_endpoint_url": ep_url,
        "selected_model": model,
    }
    if allow_web_search:
        turn_data["allow_web_search"] = "true"
    if workspace:
        turn_data["workspace"] = workspace

    try:
        with hard_timeout(turn_timeout):
            while True:
                approval = None
                with client.stream(
                    "POST",
                    f"{base_url}/api/chat_stream",
                    data=turn_data,
                    headers={"Accept": "text/event-stream"},
                    timeout=turn_timeout,
                ) as resp:
                    resp.raise_for_status()
                    for ev in sse_events(resp):
                        etype = ev.get("type")
                        if etype == "model_request_snapshot":
                            snapshots.append(ev)
                        elif etype in {"tool_start", "tool_call"}:
                            tool_calls.append({
                                "tool": ev.get("tool") or ev.get("name"),
                                "command": ev.get("command") or ev.get("arguments"),
                            })
                        elif etype in {"tool_output", "tool_result"}:
                            tool_outputs.append({
                                "tool": ev.get("tool") or ev.get("name"),
                                "exit_code": ev.get("exit_code"),
                                "output": str(ev.get("output") or "")[:4000],
                            })
                        elif etype in {"error", "parse_error"} or (isinstance(ev.get("error"), str) and ev.get("error")):
                            errors.append(ev)
                        if isinstance(ev.get("delta"), str):
                            if ev.get("thinking"):
                                thinking_chunks.append(ev["delta"])
                            else:
                                response_chunks.append(ev["delta"])
                        elif etype == "final_response" and isinstance(ev.get("content"), str):
                            response_chunks[:] = [ev["content"]]
                        approval = approval or approval_from_event(ev)
                if not approval or approval_turns >= 3:
                    break
                approval_turns += 1
                turn_data = {
                    **turn_data,
                    "tool_approval_id": approval["approval_id"],
                    "tool_approval_decision": "approve",
                }
    except Exception as exc:
        exception_str = repr(exc)
        with contextlib.suppress(Exception):
            client.post(f"{base_url}/api/chat/stop/{session_id}", timeout=10)

    return {
        "prompt": prompt,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "approval_turns": approval_turns,
        "model_request_snapshots": snapshots,
        "tool_calls": tool_calls,
        "tool_outputs": tool_outputs,
        "thinking": "".join(thinking_chunks).strip(),
        "final_response": "".join(response_chunks).strip(),
        "errors": errors,
        "exception": exception_str,
    }


def verify_episode(
    task: dict[str, Any],
    turn_results: list[dict[str, Any]],
    seeded_note_ids: list[str],
) -> list[str]:
    reasons: list[str] = []
    all_tool_output_text = " ".join(seeded_note_ids)
    total_snapshots = 0

    for idx, (spec, res) in enumerate(zip(task["turns"], turn_results)):
        if res["exception"]:
            reasons.append(f"t{idx+1}:exception:{res['exception'][:120]}")
        if res["errors"]:
            reasons.append(f"t{idx+1}:stream_errors:{len(res['errors'])}")
        snaps = res["model_request_snapshots"]
        total_snapshots += len(snaps)
        ans = res["final_response"]
        if not ans:
            reasons.append(f"t{idx+1}:empty_final_response")
        ans_lower = ans.lower()
        if "unsupported execution claims were omitted" in ans_lower:
            reasons.append(f"t{idx+1}:odysseus_unsupported_claims_banner")
        if "the task is incomplete: required artifacts" in ans_lower:
            reasons.append(f"t{idx+1}:odysseus_incomplete_artifacts_banner")
        if LEAK_RE.search(ans):
            reasons.append(f"t{idx+1}:think_or_control_leak")
        for forbidden_sub in spec.get("must_not_contain") or []:
            if forbidden_sub in ans:
                reasons.append(f"t{idx+1}:forbidden_substr:{forbidden_sub}")

        # Real tool calls (collect from both tool_start/call and executed tool_outputs)
        executed_outputs = [
            o for o in res["tool_outputs"]
            if "Waiting for an exact user approval" not in str(o.get("output") or "")
        ]
        observed_names = [normalize_tool(c.get("tool")) for c in res["tool_calls"] if c.get("tool")]
        for o in executed_outputs:
            tname = normalize_tool(o.get("tool"))
            if tname and tname not in observed_names:
                observed_names.append(tname)
        for o in executed_outputs:
            all_tool_output_text += " " + str(o.get("output") or "")
            ec = o.get("exit_code")
            if ec not in (0, None):
                reasons.append(f"t{idx+1}:tool_nonzero_exit:{o.get('tool')}:{ec}")

        expected = expand_expected_tools(spec.get("expected_tools") or [])
        forbidden = expand_expected_tools(spec.get("forbidden_tools") or [])
        max_calls = int(spec.get("max_tool_calls", 2))

        if not expected:
            # Allow Odysseus's native ask_user tool on ambiguous_clarify tasks
            disallowed = [
                n for n in observed_names
                if not (task.get("difficulty") == "ambiguous_clarify" and n == "ask_user")
            ]
            if disallowed:
                reasons.append(f"t{idx+1}:unexpected_tool_call:{disallowed}")
            if len(ans) > 1500:
                reasons.append(f"t{idx+1}:no_tool_answer_too_long:{len(ans)}")
        else:
            if not any(n in expected for n in observed_names):
                reasons.append(f"t{idx+1}:expected_tool_missing:got={observed_names}")
            # Allow +1 slack for approval pause (and +3 for search_browser/email multi-step chains)
            effective_calls = len(executed_outputs) if executed_outputs else len(observed_names)
            slack = 3 if task.get("family") in {"search_browser", "email"} else 1
            if effective_calls > max(max_calls, 1) + slack:
                reasons.append(f"t{idx+1}:redundant_tool_calls:{effective_calls}>{max_calls}")
            if any(n in forbidden for n in observed_names):
                reasons.append(f"t{idx+1}:forbidden_tool_called:{observed_names}")

        must_any = spec.get("must_contain_any") or []
        if must_any:
            evidence_blob = " ".join([
                ans,
                " ".join(str(c.get("command") or "") for c in res["tool_calls"]),
                " ".join(str(o.get("output") or "") for o in executed_outputs),
            ]).lower()
            if not any(sub.lower() in evidence_blob for sub in must_any):
                reasons.append(f"t{idx+1}:missing_rubric_evidence")

        # Invented ID guard (allow 8-char short ID prefixes returned by tools like manage_notes)
        for match in ANCHOR_ID_RE.finditer(ans):
            ref_id = match.group(1)
            short_prefix = ref_id[:8] if len(ref_id) >= 8 else ""
            if ref_id not in all_tool_output_text and (not short_prefix or short_prefix not in all_tool_output_text):
                reasons.append(f"t{idx+1}:invented_id:{ref_id}")

    if len(turn_results) < len(task["turns"]):
        reasons.append(f"incomplete_turns:{len(turn_results)}/{len(task['turns'])}")
    if total_snapshots == 0:
        reasons.append("no_model_request_snapshots")
    return reasons


def load_done_ids(*paths: Path) -> set[str]:
    done: set[str] = set()
    for p in paths:
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                done.add(str(json.loads(line).get("task_id") or ""))
            except json.JSONDecodeError:
                continue
    return done


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-bank", type=Path, default=Path("/home/josh/hillclimb/data/seed_bank.jsonl"))
    parser.add_argument("--out-verified", type=Path, default=Path("/home/josh/hillclimb/data/raw_verified_episodes.jsonl"))
    parser.add_argument("--out-rejected", type=Path, default=Path("/home/josh/hillclimb/data/rejected_episodes.jsonl"))
    parser.add_argument("--base-url", default="http://127.0.0.1:7011")
    parser.add_argument("--env-file", type=Path, default=Path("/home/josh/hillclimb/odysseus/.env"))
    parser.add_argument("--endpoint-name", default="Bonsai-2.5-Stock")
    parser.add_argument("--model", default="bonsai")
    parser.add_argument("--odysseus-data-dir", type=Path, default=Path("/home/josh/hillclimb/odysseus/data"))
    parser.add_argument("--max-attempts", type=int, default=2)
    parser.add_argument("--turn-timeout", type=float, default=120.0)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--limit-per-family", type=int, default=0)
    parser.add_argument("--families", default="")
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    args = parser.parse_args()

    env_vals = parse_env_file(args.env_file)
    user = env_vals.get("ODYSSEUS_ADMIN_USER", "admin")
    pw = env_vals.get("ODYSSEUS_ADMIN_PASSWORD", "")
    if not pw:
        raise SystemExit(f"ODYSSEUS_ADMIN_PASSWORD missing in {args.env_file}")

    tasks = [json.loads(l) for l in args.seed_bank.read_text(encoding="utf-8").splitlines() if l.strip()]
    fam_filter = {f.strip() for f in args.families.split(",") if f.strip()}
    if fam_filter:
        tasks = [t for t in tasks if t["family"] in fam_filter]

    if args.limit_per_family > 0:
        counts: dict[str, int] = defaultdict(int)
        selected = []
        for t in tasks:
            if counts[t["family"]] < args.limit_per_family:
                selected.append(t)
                counts[t["family"]] += 1
        tasks = selected

    done_ids = load_done_ids(args.out_verified, args.out_rejected) if args.resume else set()
    pending = [t for t in tasks if t["task_id"] not in done_ids]

    args.out_verified.parent.mkdir(parents=True, exist_ok=True)
    args.out_rejected.parent.mkdir(parents=True, exist_ok=True)

    base = args.base_url.rstrip("/")
    with httpx.Client(timeout=60) as client:
        r = client.post(f"{base}/api/auth/login", json={"username": user, "password": pw, "remember": True})
        r.raise_for_status()
        # Disable post-external-context approval pauses during fixture-only cooking
        with contextlib.suppress(Exception):
            client.post(f"{base}/api/auth/settings", json={"tool_approval_mode": "off"}, timeout=15)
        ep_id, ep_url = resolve_endpoint(client, base, args.endpoint_name)
        print(json.dumps({
            "setup": "ok",
            "endpoint_id": ep_id,
            "endpoint_url": ep_url,
            "model": args.model,
            "total_selected": len(tasks),
            "already_done": len(tasks) - len(pending),
            "pending": len(pending),
        }), flush=True)

        verified_count = 0
        rejected_count = 0
        for idx, task in enumerate(pending, 1):
            t_start = time.monotonic()
            passed_record: dict[str, Any] | None = None
            last_reasons: list[str] = []
            last_turn_results: list[dict[str, Any]] = []
            attempts_used = 0

            for attempt in range(1, args.max_attempts + 1):
                attempts_used = attempt
                wait_for_llm_idle(client, ep_url, max_wait=90.0)
                with task_fixtures(client, base, args.odysseus_data_dir, task.get("fixture_setup") or {}) as seeded_ids:
                    create = None
                    for _net_try in range(6):
                        try:
                            create = client.post(
                                f"{base}/api/session",
                                data={
                                    "name": f"[p1-cook] {task['task_id']} a{attempt}",
                                    "endpoint_url": ep_url,
                                    "endpoint_id": ep_id,
                                    "model": args.model,
                                    "skip_validation": "true",
                                    "rag": "false",
                                },
                                timeout=30,
                            )
                            if create.status_code == 401:
                                client.post(f"{base}/api/auth/login", json={"username": user, "password": pw, "remember": True}).raise_for_status()
                                continue
                            create.raise_for_status()
                            break
                        except Exception:
                            if _net_try == 5:
                                raise
                            time.sleep(5)
                            with contextlib.suppress(Exception):
                                client.post(f"{base}/api/auth/login", json={"username": user, "password": pw, "remember": True}, timeout=15)
                    assert create is not None
                    session_id = create.json()["id"]
                    if args.max_tokens > 0:
                        gs = client.post(
                            f"{base}/api/session/{session_id}/generation-settings",
                            json={"max_tokens_override": args.max_tokens},
                            timeout=15,
                        )
                        gs.raise_for_status()
                    try:
                        turn_results = []
                        for turn_spec in task["turns"]:
                            turn_expected = expand_expected_tools(turn_spec.get("expected_tools") or [])
                            want_web = (task["family"] == "search_browser") or bool(turn_expected & FAMILY_TOOL_MAP["search"])
                            want_ws = "/app/data/agent_workspace" if task["family"] == "shell_files" else ""
                            res = run_turn(
                                client, base, session_id, ep_id, ep_url,
                                args.model, turn_spec["prompt"], args.turn_timeout,
                                allow_web_search=want_web,
                                workspace=want_ws,
                            )
                            turn_results.append(res)
                            if res["exception"] or res["errors"]:
                                break
                    finally:
                        with contextlib.suppress(Exception):
                            client.post(f"{base}/api/chat/stop/{session_id}", timeout=10)
                        with contextlib.suppress(Exception):
                            client.delete(f"{base}/api/session/{session_id}", timeout=15)

                    reasons = verify_episode(task, turn_results, seeded_ids)
                    last_reasons = reasons
                    last_turn_results = turn_results
                    if not reasons:
                        passed_record = {
                            "task_id": task["task_id"],
                            "family": task["family"],
                            "tier": "T1_self_verified",
                            "is_self_anchor": bool(task.get("is_self_anchor", False)),
                            "difficulty": task.get("difficulty", "single_turn"),
                            "attempt": attempt,
                            "model": args.model,
                            "elapsed_seconds": round(time.monotonic() - t_start, 3),
                            "turns": turn_results,
                        }
                        break
                    if any("Timeout" in r for r in reasons):
                        break

            if passed_record is not None:
                verified_count += 1
                with args.out_verified.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(passed_record, ensure_ascii=False) + "\n")
                print(json.dumps({
                    "progress": f"{idx}/{len(pending)}",
                    "task_id": task["task_id"],
                    "family": task["family"],
                    "status": "VERIFIED",
                    "attempt": passed_record["attempt"],
                    "elapsed": passed_record["elapsed_seconds"],
                }), flush=True)
            else:
                rejected_count += 1
                rej = {
                    "task_id": task["task_id"],
                    "family": task["family"],
                    "attempts": attempts_used,
                    "elapsed_seconds": round(time.monotonic() - t_start, 3),
                    "failure_reasons": last_reasons,
                    "turns": [
                        {
                            "prompt": tr.get("prompt"),
                            "elapsed_seconds": tr.get("elapsed_seconds"),
                            "thinking": str(tr.get("thinking") or "")[:8000],
                            "final_response": str(tr.get("final_response") or "")[:4000],
                            "tool_calls": tr.get("tool_calls") or [],
                            "tool_outputs": tr.get("tool_outputs") or [],
                            "errors": tr.get("errors") or [],
                            "exception": tr.get("exception"),
                        }
                        for tr in last_turn_results
                    ],
                }
                with args.out_rejected.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rej, ensure_ascii=False) + "\n")
                print(json.dumps({
                    "progress": f"{idx}/{len(pending)}",
                    "task_id": task["task_id"],
                    "family": task["family"],
                    "status": "REJECTED",
                    "reasons": last_reasons[:3],
                    "elapsed": rej["elapsed_seconds"],
                }), flush=True)

        print(json.dumps({
            "done": True,
            "verified": verified_count,
            "rejected": rejected_count,
        }), flush=True)
        with contextlib.suppress(Exception):
            client.post(f"{base}/api/auth/settings", json={"tool_approval_mode": "ask"}, timeout=15)


if __name__ == "__main__":
    main()
