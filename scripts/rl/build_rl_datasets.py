#!/usr/bin/env python3
"""Build leak-free RL datasets (ReST-EM, DPO preference pairs, On-Policy GRPO prompts).

Strictly uses ONLY train-split tasks and enforces zero overlap with val/test splits.
Pure-Python (stdlib only), fast and fully unit-testable on CPU.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + ("\n" if rows else ""),
        encoding="utf-8",
    )


def _parse_tc_args(tc: dict[str, Any]) -> dict[str, Any]:
    fn = tc.get("function") or {}
    args = fn.get("arguments")
    if isinstance(args, dict):
        return args
    if isinstance(args, str):
        try:
            parsed = json.loads(args)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    return {}


def _is_odysseus_wrapper_msg(msg: dict[str, Any]) -> bool:
    """Return True if a message is an Odysseus injected context/safety/nudge wrapper."""
    role = msg.get("role")
    if role == "system":
        return True
    if role == "user":
        content = str(msg.get("content") or "").lstrip()
        if (
            content.startswith("UNTRUSTED SOURCE DATA")
            or content.startswith("[Context")
            or content.startswith("System reminder:")
            or content.startswith("[System")
        ):
            return True
    return False


def is_stripped_historical_assistant_turn(
    ep: dict[str, Any],
    msgs: list[dict[str, Any]],
    idx: int,
) -> bool:
    """Return True iff msgs[idx] is an assistant turn whose prior tool_calls were stripped by Odysseus.

    Walks backward past Odysseus-injected wrapper/nudge messages to find the true triggering
    message. If it hits `role == 'tool'`, this is a genuine post-tool final answer (NOT stripped).
    """
    m = msgs[idx]
    if m.get("role") != "assistant":
        return False
    if m.get("tool_calls"):
        return False
    fam = ep.get("family", "unknown")
    if fam == "general" or bool(ep.get("is_self_anchor", False)):
        return False
    for back in range(idx - 1, -1, -1):
        prev = msgs[back]
        if prev.get("role") == "tool":
            return False
        if _is_odysseus_wrapper_msg(prev):
            continue
        if prev.get("role") == "user":
            return True
        if prev.get("role") == "assistant":
            return False
    return True


def extract_decision_points(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Extract clean assistant decision points (prefix + tools + ground_truth) from SFT episodes.

    Skips Odysseus-stripped historical action turns while preserving all genuine post-tool
    final answers (including those preceded by UNTRUSTED SOURCE DATA or context wrappers).
    """
    points: list[dict[str, Any]] = []
    for ep in rows:
        tid = ep["task_id"]
        fam = ep.get("family", "unknown")
        tools = ep.get("tools") or []
        msgs = ep.get("messages") or []
        for idx, m in enumerate(msgs):
            if m.get("role") != "assistant":
                continue
            prefix = msgs[:idx]
            if not prefix:
                continue
            tcs = m.get("tool_calls") or []
            if tcs:
                first = tcs[0]
                fn_name = str((first.get("function") or {}).get("name") or "")
                gold_args = _parse_tc_args(first)
                gt = {
                    "is_no_tool": False,
                    "expected_tool": fn_name,
                    "expected_action": gold_args.get("action"),
                    "expected_args": gold_args,
                    "max_calls": max(1, len(tcs)),
                }
            else:
                if is_stripped_historical_assistant_turn(ep, msgs, idx):
                    continue
                gt = {
                    "is_no_tool": True,
                    "expected_tool": None,
                    "expected_action": None,
                    "expected_args": {},
                    "max_calls": 0,
                }
            points.append({
                "point_id": f"{tid}__m{idx}",
                "task_id": tid,
                "family": fam,
                "turn_msg_idx": idx,
                "tools": tools,
                "messages": prefix,
                "gold_assistant": m,
                "ground_truth": gt,
            })
    return points


def _build_hard_negative_for_point(
    pt: dict[str, Any],
    rng: random.Random,
) -> tuple[dict[str, Any], str] | None:
    """Create a realistic taxonomy-grounded rejected assistant turn for DPO training.

    Targets Telemachus's measured failure classes:
    1. Redundant duplicate tool calls (2 calls instead of 1)
    2. Wrong sub-action (e.g., list instead of create/delete)
    3. Missing required argument / empty arguments
    4. Spurious tool call on a no-tool turn
    """
    gt = pt["ground_truth"]
    gold = pt["gold_assistant"]
    tools = pt["tools"]

    if not gt["is_no_tool"]:
        tcs = gold.get("tool_calls") or []
        if not tcs:
            return None
        first = copy.deepcopy(tcs[0])
        fn = first.get("function") or {}
        args = _parse_tc_args(first)

        candidates: list[tuple[dict[str, Any], str]] = []

        # Failure class 1: Redundant duplicate tool call (Gate C primary target!)
        dup_second = copy.deepcopy(first)
        dup_second["id"] = str(first.get("id") or "call_0") + "_dup"
        candidates.append((
            {"role": "assistant", "content": gold.get("content") or "", "tool_calls": [first, dup_second]},
            "redundant_duplicate_call",
        ))

        # Failure class 2: Wrong action routing
        if "action" in args and isinstance(args["action"], str):
            alt_actions = [a for a in ("list", "search", "get", "delete", "create", "update") if a != args["action"]]
            wrong_act = copy.deepcopy(first)
            wrong_args = dict(args)
            wrong_args["action"] = rng.choice(alt_actions)
            wrong_act["function"]["arguments"] = wrong_args
            candidates.append((
                {"role": "assistant", "content": "", "tool_calls": [wrong_act]},
                "wrong_action_routing",
            ))

        # Failure class 3: Empty / missing arguments
        if len(args) >= 1:
            empty_call = copy.deepcopy(first)
            empty_call["function"]["arguments"] = {}
            candidates.append((
                {"role": "assistant", "content": "", "tool_calls": [empty_call]},
                "missing_required_args",
            ))

        return rng.choice(candidates)

    # No-tool turn: if tools are offered, synthesize a spurious tool call
    if tools:
        t0 = rng.choice(tools)
        fn_name = str((t0.get("function") or {}).get("name") or "")
        if fn_name:
            spurious = {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "call_spurious_0", "type": "function", "function": {"name": fn_name, "arguments": {"action": "list"}}}
                ],
            }
            return spurious, "spurious_tool_call"
    return None


def build_dpo_pairs(
    train_rows: list[dict[str, Any]],
    pilot_rollouts: list[dict[str, Any]],
    held_out_ids: set[str],
    seed: int = 42,
    spurious_cap_ratio: float = 0.45,
) -> list[dict[str, Any]]:
    """Build DPO preference pairs from (1) real pilot rollout contrasts and (2) train-split hard negatives.

    Caps synthetic spurious-tool-call pairs relative to tool-calling pairs so DPO does not
    over-suppress tool calling.
    """
    rng = random.Random(seed)
    pairs: list[dict[str, Any]] = []

    # 1. Real on-policy rollout contrast pairs from pilot_rollouts.jsonl
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in pilot_rollouts:
        if r.get("task_id") in held_out_ids:
            continue
        by_task[r["task_id"]].append(r)

    for tid, recs in sorted(by_task.items()):
        # Sort highest reward first
        ranked = sorted(recs, key=lambda x: float((x.get("score") or {}).get("reward", 0.0)), reverse=True)
        if len(ranked) < 2:
            continue
        best = ranked[0]
        worst = ranked[-1]
        r_best = float((best.get("score") or {}).get("reward", 0.0))
        r_worst = float((worst.get("score") or {}).get("reward", 0.0))
        if r_best - r_worst < 0.25:
            continue
        best_calls = best.get("llm_calls") or []
        worst_calls = worst.get("llm_calls") or []
        if not best_calls or not worst_calls:
            continue
        # Compare call 0 (same initial prompt!)
        c_best = best_calls[0]
        c_worst = worst_calls[0]
        msg_best = c_best.get("assistant_message") or {}
        msg_worst = c_worst.get("assistant_message") or {}
        if msg_best and msg_worst and msg_best != msg_worst:
            req = c_best.get("request") or {}
            pairs.append({
                "pair_id": f"rollout_{tid}_0",
                "task_id": tid,
                "family": best.get("family", "unknown"),
                "source": "pilot_rollout_contrast",
                "reward_margin": round(r_best - r_worst, 4),
                "tools": req.get("tools") or [],
                "prompt_messages": req.get("messages") or [],
                "chosen": msg_best,
                "rejected": msg_worst,
            })

    # 2. Hard-negative pairs from train split decision points
    train_clean = [r for r in train_rows if r["task_id"] not in held_out_ids]
    points = extract_decision_points(train_clean)
    tool_pairs: list[dict[str, Any]] = []
    spurious_pairs: list[dict[str, Any]] = []
    for pt in points:
        neg = _build_hard_negative_for_point(pt, rng)
        if neg is None:
            continue
        rej_msg, neg_type = neg
        if rej_msg == pt["gold_assistant"]:
            continue
        rec = {
            "pair_id": f"neg_{pt['point_id']}",
            "task_id": pt["task_id"],
            "family": pt["family"],
            "source": f"synthetic_{neg_type}",
            "reward_margin": 1.0,
            "tools": pt["tools"],
            "prompt_messages": pt["messages"],
            "chosen": pt["gold_assistant"],
            "rejected": rej_msg,
        }
        if neg_type == "spurious_tool_call":
            spurious_pairs.append(rec)
        else:
            tool_pairs.append(rec)

    pairs.extend(tool_pairs)
    if spurious_pairs and spurious_cap_ratio >= 0.0:
        max_spurious = max(1, int(round(len(pairs) * spurious_cap_ratio))) if pairs else len(spurious_pairs)
        rng.shuffle(spurious_pairs)
        pairs.extend(spurious_pairs[:max_spurious])
    else:
        pairs.extend(spurious_pairs)

    assert all(p["task_id"] not in held_out_ids for p in pairs), "LEAK: held-out task in DPO pairs!"
    return pairs


def build_rest_em_dataset(
    train_rows: list[dict[str, Any]],
    pilot_rollouts: list[dict[str, Any]],
    held_out_ids: set[str],
) -> list[dict[str, Any]]:
    """Build ReST-EM dataset: strict 1-call verified winners (no redundant calls, no leaks)."""
    out: list[dict[str, Any]] = []
    # Include strict winning rollouts from pilot_rollouts
    for r in pilot_rollouts:
        tid = r.get("task_id")
        if tid in held_out_ids:
            continue
        sc = r.get("score") or {}
        if not sc.get("passed_strict"):
            continue
        calls = r.get("llm_calls") or []
        if not calls:
            continue
        last_call = calls[-1]
        req = last_call.get("request") or {}
        amsg = last_call.get("assistant_message") or {}
        msgs = list(req.get("messages") or [])
        if amsg:
            clean_a = {"role": "assistant", "content": str(amsg.get("content") or "")}
            if amsg.get("tool_calls"):
                clean_a["tool_calls"] = amsg["tool_calls"]
            msgs.append(clean_a)
        out.append({
            "task_id": f"{tid}_rest_r{r.get('rollout_idx', 0)}",
            "source_task_id": tid,
            "family": r.get("family", "unknown"),
            "source": "pilot_strict_winner",
            "tools": req.get("tools") or [],
            "messages": msgs,
        })

    # Also include strict 1-call-per-turn train SFT episodes as anchors (prevents catastrophic drift)
    for ep in train_rows:
        if ep["task_id"] in held_out_ids:
            continue
        # Reject any assistant message with >1 tool call
        has_multi_call = any(
            len(m.get("tool_calls") or []) > 1
            for m in (ep.get("messages") or [])
            if m.get("role") == "assistant"
        )
        if has_multi_call:
            continue
        out.append({
            "task_id": ep["task_id"],
            "source_task_id": ep["task_id"],
            "family": ep.get("family", "unknown"),
            "source": "train_strict_anchor",
            "tools": ep.get("tools") or [],
            "messages": ep.get("messages") or [],
        })

    assert all(r["source_task_id"] not in held_out_ids for r in out), "LEAK: held-out task in ReST-EM!"
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-jsonl", type=Path, default=Path("/home/josh/hillclimb/data/telemachus-sft-train.jsonl"))
    parser.add_argument("--val-jsonl", type=Path, default=Path("/home/josh/hillclimb/data/telemachus-sft-val.jsonl"))
    parser.add_argument("--test-jsonl", type=Path, default=Path("/home/josh/hillclimb/data/telemachus-sft-test.jsonl"))
    parser.add_argument("--pilot-rollouts", type=Path, default=Path("/home/josh/hillclimb/runs/rl/pilot_rollouts.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("/home/josh/hillclimb/runs/rl/datasets"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_rows = load_jsonl(args.train_jsonl)
    val_rows = load_jsonl(args.val_jsonl)
    test_rows = load_jsonl(args.test_jsonl)
    pilot_rollouts = load_jsonl(args.pilot_rollouts)

    held_out_ids = {r["task_id"] for r in val_rows} | {r["task_id"] for r in test_rows}

    dpo_pairs = build_dpo_pairs(train_rows, pilot_rollouts, held_out_ids, seed=args.seed)
    rest_em = build_rest_em_dataset(train_rows, pilot_rollouts, held_out_ids)
    grpo_prompts = extract_decision_points([r for r in train_rows if r["task_id"] not in held_out_ids])
    test_points = extract_decision_points(test_rows)

    write_jsonl(args.out_dir / "dpo_pairs_train.jsonl", dpo_pairs)
    write_jsonl(args.out_dir / "rest_em_train.jsonl", rest_em)
    write_jsonl(args.out_dir / "grpo_prompts_train.jsonl", grpo_prompts)
    write_jsonl(args.out_dir / "eval_test_points.jsonl", test_points)

    summary = {
        "dpo_pairs_train": len(dpo_pairs),
        "dpo_sources": dict(Counter(p["source"] for p in dpo_pairs)),
        "rest_em_train": len(rest_em),
        "rest_em_sources": dict(Counter(r["source"] for r in rest_em)),
        "grpo_prompts_train": len(grpo_prompts),
        "grpo_tool_points": sum(1 for p in grpo_prompts if not p["ground_truth"]["is_no_tool"]),
        "grpo_notool_points": sum(1 for p in grpo_prompts if p["ground_truth"]["is_no_tool"]),
        "eval_test_points": len(test_points),
        "eval_test_tool_points": sum(1 for p in test_points if not p["ground_truth"]["is_no_tool"]),
        "eval_test_notool_points": sum(1 for p in test_points if p["ground_truth"]["is_no_tool"]),
        "held_out_overlap_check": 0,
    }
    (args.out_dir / "rl_datasets_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
