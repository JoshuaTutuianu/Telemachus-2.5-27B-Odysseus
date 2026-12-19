#!/usr/bin/env python3
"""Sanitize, shape, deduplicate, and split verified T1 episodes into telemachus-sft.jsonl.

Apache-2.0 standalone script (stdlib only). Produces:
  - telemachus-sft.jsonl (all clean examples with split tag)
  - telemachus-sft-train.jsonl / -val.jsonl / -test.jsonl (80/10/10 by task_id)
  - manifest.json (per-family counts, token stats, dedupe/leak/PII report)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


PII_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b100\.\d{1,3}\.\d{1,3}\.\d{1,3}\b"), "127.0.0.1"),
    (re.compile(r"\b192\.168\.\d{1,3}\.\d{1,3}\b"), "127.0.0.1"),
    (re.compile(r"/home/[A-Za-z0-9_.-]+/"), "/workspace/"),
    (re.compile(r"\b(?:sk-|ghp_|hf_)[A-Za-z0-9_-]{16,}\b"), "[REDACTED_TOKEN]"),
    (re.compile(r"\bpewds\b", re.I), "user"),
]
META_RE = re.compile(
    r"\b(?:sft|fixture|harness|synthetic|training trace|domain audit|audit fixture|smoke test)\b",
    re.I,
)
LEAK_RE = re.compile(r"<think>|</think>|\|end|<\|")
ODYSSEUS_SPOILED_BANNER_RE = re.compile(
    r"unsupported execution claims were omitted|the task is incomplete:\s*required artifacts",
    re.I,
)
ODYSSEUS_EXT_OP_FOOTER_RE = re.compile(
    r"(?:\s*External operation [^\n]+? reported success; any external change it made was not independently verified\.)+",
    re.I,
)
PII_AUDIT_RE = re.compile(r"100\.75\.|192\.168\.|/home/josh/|sk-[A-Za-z0-9]{16,}|hf_[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{16,}")


def sanitize_text(text: str) -> str:
    out = text
    for pat, repl in PII_PATTERNS:
        out = pat.sub(repl, out)
    out = ODYSSEUS_EXT_OP_FOOTER_RE.sub("", out).strip()
    return out


def sanitize_obj(obj: Any) -> Any:
    if isinstance(obj, str):
        return sanitize_text(obj)
    if isinstance(obj, list):
        return [sanitize_obj(x) for x in obj]
    if isinstance(obj, dict):
        return {k: sanitize_obj(v) for k, v in obj.items()}
    return obj


def build_training_messages(episode: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build ChatML/OpenAI training messages + tools from captured model_request_snapshots."""
    turns = episode.get("turns") or []
    first_snap = None
    for t in turns:
        snaps = t.get("model_request_snapshots") or []
        if snaps:
            first_snap = snaps[0]
            break
    if not first_snap:
        return [], []

    tools = sanitize_obj(first_snap.get("tools") or [])
    # Start from the last snapshot of the final turn (contains full multi-round history up to last call)
    # and append the verified final assistant response.
    last_turn = turns[-1]
    last_snaps = last_turn.get("model_request_snapshots") or []
    base_messages = last_snaps[-1].get("messages") if last_snaps else first_snap.get("messages") or []
    return _clean_turn_messages(base_messages, str(last_turn.get("final_response") or "")), tools


def _clean_turn_messages(base_messages: list[dict[str, Any]], final_response: str) -> list[dict[str, Any]]:
    clean_messages: list[dict[str, Any]] = []
    for m in base_messages:
        role = m.get("role")
        if role not in {"system", "user", "assistant", "tool"}:
            continue
        entry: dict[str, Any] = {"role": role, "content": sanitize_text(str(m.get("content") or ""))}
        if m.get("tool_calls"):
            entry["tool_calls"] = sanitize_obj(m["tool_calls"])
        if m.get("tool_call_id"):
            entry["tool_call_id"] = str(m["tool_call_id"])
        if m.get("name"):
            entry["name"] = str(m["name"])
        clean_messages.append(entry)

    final_ans = sanitize_text(final_response).strip()
    if final_ans:
        if not clean_messages or clean_messages[-1].get("role") != "assistant" or clean_messages[-1].get("content") != final_ans:
            clean_messages.append({"role": "assistant", "content": final_ans})
    return clean_messages


def build_per_turn_unstripped_records(episode: dict[str, Any]) -> list[tuple[int, list[dict[str, Any]], list[dict[str, Any]]]]:
    """Extract one clean record per turn using each turn's own last model_request_snapshot.

    Recovers Turn 0..N-2 tool_calls that Odysseus strips from subsequent turns' history.
    Returns list of (turn_idx, messages, tools).
    """
    out: list[tuple[int, list[dict[str, Any]], list[dict[str, Any]]]] = []
    turns = episode.get("turns") or []
    for t_idx, turn in enumerate(turns):
        snaps = turn.get("model_request_snapshots") or []
        if not snaps:
            continue
        last_snap = snaps[-1]
        tools = sanitize_obj(last_snap.get("tools") or [])
        msgs = _clean_turn_messages(last_snap.get("messages") or [], str(turn.get("final_response") or ""))
        if msgs and any(m["role"] == "assistant" for m in msgs):
            out.append((t_idx, msgs, tools))
    return out


def approx_tokens(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> int:
    chars = len(json.dumps(messages, ensure_ascii=False)) + len(json.dumps(tools, ensure_ascii=False))
    return int(chars / 3.8)


def stratified_split(examples: list[dict[str, Any]], seed: int) -> dict[str, list[dict[str, Any]]]:
    rng = random.Random(seed)
    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ex in examples:
        by_family[ex["family"]].append(ex)

    splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for fam in sorted(by_family):
        items = list(by_family[fam])
        rng.shuffle(items)
        n = len(items)
        if n <= 2:
            n_val, n_test = 0, 0
        elif n < 10:
            n_val, n_test = 1, 1
        else:
            n_val = max(1, round(n * 0.10))
            n_test = max(1, round(n * 0.10))
        n_train = max(1, n - n_val - n_test)
        for ex in items[:n_train]:
            ex["split"] = "train"
            splits["train"].append(ex)
        for ex in items[n_train:n_train + n_val]:
            ex["split"] = "val"
            splits["val"].append(ex)
        for ex in items[n_train + n_val:]:
            ex["split"] = "test"
            splits["test"].append(ex)
    return splits


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + ("\n" if rows else ""),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verified", type=Path, default=Path("/home/josh/hillclimb/data/raw_verified_episodes.jsonl"))
    parser.add_argument("--rejected", type=Path, default=Path("/home/josh/hillclimb/data/rejected_episodes.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("/home/josh/hillclimb/data"))
    parser.add_argument("--max-tokens-approx", type=int, default=16384)
    parser.add_argument("--seed", type=int, default=20261212)
    args = parser.parse_args()

    verified_rows = [json.loads(l) for l in args.verified.read_text(encoding="utf-8").splitlines() if l.strip()] if args.verified.exists() else []
    rejected_rows = [json.loads(l) for l in args.rejected.read_text(encoding="utf-8").splitlines() if l.strip()] if args.rejected.exists() else []

    dropped = Counter()
    seen_hashes: set[str] = set()
    seen_tasks: set[str] = set()
    clean_examples: list[dict[str, Any]] = []

    for ep in verified_rows:
        tid = str(ep.get("task_id") or "")
        if not tid or tid in seen_tasks:
            dropped["duplicate_task_id"] += 1
            continue
        messages, tools = build_training_messages(ep)
        if not messages or not any(m["role"] == "assistant" for m in messages):
            dropped["missing_assistant_or_messages"] += 1
            continue

        user_prompts = [t.get("prompt", "") for t in ep.get("turns") or []]
        assistant_texts = [t.get("final_response", "") for t in ep.get("turns") or []]
        combined_ua = " ".join(user_prompts + assistant_texts)
        if META_RE.search(combined_ua):
            dropped["meta_hygiene"] += 1
            continue
        if LEAK_RE.search(" ".join(assistant_texts)):
            dropped["think_leak"] += 1
            continue
        if ODYSSEUS_SPOILED_BANNER_RE.search(" ".join(assistant_texts)):
            dropped["odysseus_error_banner"] += 1
            continue

        tok_est = approx_tokens(messages, tools)
        if tok_est > args.max_tokens_approx:
            dropped["over_token_limit"] += 1
            continue

        content_hash = hashlib.sha256(
            json.dumps({"u": user_prompts, "a": assistant_texts}, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        if content_hash in seen_hashes:
            dropped["duplicate_content"] += 1
            continue
        seen_hashes.add(content_hash)
        seen_tasks.add(tid)

        clean_examples.append({
            "task_id": tid,
            "family": ep["family"],
            "tier": ep.get("tier", "T1_self_verified"),
            "is_self_anchor": bool(ep.get("is_self_anchor", False)),
            "difficulty": ep.get("difficulty", "single_turn"),
            "loss_mask": "assistant_only",
            "approx_tokens": tok_est,
            "user_prompts": [sanitize_text(p) for p in user_prompts],
            "tools": tools,
            "messages": messages,
        })

    splits = stratified_split(clean_examples, args.seed)
    all_rows = splits["train"] + splits["val"] + splits["test"]

    write_jsonl(args.out_dir / "telemachus-sft.jsonl", all_rows)
    write_jsonl(args.out_dir / "telemachus-sft-train.jsonl", splits["train"])
    write_jsonl(args.out_dir / "telemachus-sft-val.jsonl", splits["val"])
    write_jsonl(args.out_dir / "telemachus-sft-test.jsonl", splits["test"])

    # Audit overlaps, PII, and leaks
    train_ids = {r["task_id"] for r in splits["train"]}
    val_ids = {r["task_id"] for r in splits["val"]}
    test_ids = {r["task_id"] for r in splits["test"]}
    train_prompts = {p.strip().lower() for r in splits["train"] for p in r["user_prompts"]}
    val_prompts = {p.strip().lower() for r in splits["val"] for p in r["user_prompts"]}
    test_prompts = {p.strip().lower() for r in splits["test"] for p in r["user_prompts"]}

    serialized_all = "\n".join(json.dumps(r, ensure_ascii=False) for r in all_rows)
    pii_remaining = len(PII_AUDIT_RE.findall(serialized_all))
    think_remaining = sum(
        1 for r in all_rows for m in r["messages"]
        if m["role"] == "assistant" and LEAK_RE.search(str(m.get("content") or ""))
    )

    per_family: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "train": 0, "val": 0, "test": 0})
    for r in all_rows:
        per_family[r["family"]]["total"] += 1
        per_family[r["family"]][r["split"]] += 1

    toks = sorted(r["approx_tokens"] for r in all_rows)
    token_stats = {
        "min": toks[0] if toks else 0,
        "median": int(statistics.median(toks)) if toks else 0,
        "p95": toks[int(len(toks) * 0.95)] if toks else 0,
        "max": toks[-1] if toks else 0,
    }
    self_anchors = sum(1 for r in all_rows if r["is_self_anchor"])

    manifest = {
        "seed": args.seed,
        "max_tokens_approx": args.max_tokens_approx,
        "total_verified_in": len(verified_rows),
        "total_rejected_in": len(rejected_rows),
        "total_clean_out": len(all_rows),
        "splits": {k: len(v) for k, v in splits.items()},
        "self_anchor_count": self_anchors,
        "self_anchor_ratio": round(self_anchors / len(all_rows), 4) if all_rows else 0.0,
        "dropped_counts": dict(dropped),
        "per_family_counts": dict(sorted(per_family.items())),
        "token_length_stats": token_stats,
        "dedupe_and_leak_report": {
            "duplicates_dropped": dropped["duplicate_task_id"] + dropped["duplicate_content"],
            "train_val_task_overlap": len(train_ids & val_ids),
            "train_test_task_overlap": len(train_ids & test_ids),
            "val_test_task_overlap": len(val_ids & test_ids),
            "train_val_prompt_overlap": len(train_prompts & val_prompts),
            "train_test_prompt_overlap": len(train_prompts & test_prompts),
            "val_test_prompt_overlap": len(val_prompts & test_prompts),
            "pii_matches_remaining": pii_remaining,
            "think_leaks_remaining": think_remaining,
        },
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
