#!/usr/bin/env python3
"""Deterministic tool-call parser, schema validator, and verifiable RL rewarder.

Pure-Python (stdlib + optional jsonschema). Shared by:
- scripts/eval/eval_colab_heldout.py (held-out benchmark scoring)
- scripts/rl/train_telemachus_grpo.py (on-policy GRPO verifiable reward)
"""

from __future__ import annotations

import json
import re
from typing import Any

# Qwen3.5 / Hermes / ChatML tool-call extraction patterns
XML_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
XML_FN_RE = re.compile(r"<function=([^>\s]+)>\s*(.*?)\s*</function>", re.DOTALL)
XML_PARAM_RE = re.compile(r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>", re.DOTALL)
THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
LEAK_RE = re.compile(r"<think>|</think>|\|end|<\|im_start\|>|<\|im_end\|>")


def strip_thinking_blocks(text: str) -> tuple[str, bool]:
    """Strip well-formed <think>...</think> blocks and normal trailing EOS tokens.

    A leak occurs if an unclosed <think>, stray </think>, or mid-stream ChatML control
    token remains in the visible output after stripping balanced thinking blocks and
    normal trailing `<|im_end|>` / `<|endoftext|>` stop tokens.
    """
    cleaned = re.sub(r"(?:\s*(?:<\|im_end\|>|<\|endoftext\|>))+\s*$", "", text)
    visible = THINK_BLOCK_RE.sub("", cleaned).strip()
    had_leak = bool(LEAK_RE.search(visible))
    return visible, had_leak


def _coerce_value(val: str) -> Any:
    s = val.strip()
    if not s:
        return ""
    if s.lower() == "true":
        return True
    if s.lower() == "false":
        return False
    if s.lower() == "null":
        return None
    if (s.startswith("{") and s.endswith("}")) or (s.startswith("[") and s.endswith("]")):
        try:
            return json.loads(s)
        except json.JSONDecodeError:
            return s
    try:
        if "." in s:
            return float(s)
        return int(s)
    except ValueError:
        return s


def parse_tool_calls(text: str) -> tuple[list[dict[str, Any]], str, bool]:
    """Parse tool calls from raw Qwen3.5 / Hermes assistant generation text.

    Supports both:
    1. JSON inside `<tool_call>{"name": ..., "arguments": {...}}</tool_call>`
    2. Qwen3.5 XML format `<tool_call><function=name><parameter=k>v</parameter></function></tool_call>`

    Returns: (parsed_calls, residual_text, parse_error)
    """
    visible, _ = strip_thinking_blocks(text)
    calls: list[dict[str, Any]] = []
    parse_error = False

    for match in XML_TOOL_CALL_RE.finditer(visible):
        body = match.group(1).strip()
        if not body:
            parse_error = True
            continue
        # Try JSON format first
        if body.startswith("{"):
            try:
                obj = json.loads(body)
                if isinstance(obj, dict) and obj.get("name"):
                    args = obj.get("arguments", {})
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except json.JSONDecodeError:
                            parse_error = True
                            args = {}
                    if not isinstance(args, dict):
                        parse_error = True
                        args = {}
                    calls.append({"name": str(obj["name"]), "arguments": args})
                    continue
            except json.JSONDecodeError:
                parse_error = True
                continue

        # Try Qwen3.5 <function=...><parameter=...>...</parameter></function> format
        fn_match = XML_FN_RE.search(body)
        if fn_match:
            fn_name = fn_match.group(1).strip()
            fn_body = fn_match.group(2)
            args_dict: dict[str, Any] = {}
            for pm in XML_PARAM_RE.finditer(fn_body):
                k = pm.group(1).strip()
                v = _coerce_value(pm.group(2))
                args_dict[k] = v
            calls.append({"name": fn_name, "arguments": args_dict})
        else:
            parse_error = True

    residual = XML_TOOL_CALL_RE.sub("", visible).strip()
    # Unclosed <tool_call> tag is a parse error
    if "<tool_call>" in residual or "</tool_call>" in residual:
        parse_error = True
    return calls, residual, parse_error


def validate_tool_call_schema(call: dict[str, Any], tools: list[dict[str, Any]]) -> tuple[bool, list[str]]:
    """Validate a parsed tool call against the offered OpenAI tool JSON schemas."""
    errors: list[str] = []
    name = call.get("name")
    args = call.get("arguments")
    if not isinstance(args, dict):
        return False, ["arguments_not_dict"]

    schema_by_name: dict[str, dict[str, Any]] = {}
    for t in tools:
        fn = t.get("function") if isinstance(t, dict) else None
        if isinstance(fn, dict) and fn.get("name"):
            schema_by_name[str(fn["name"])] = fn.get("parameters") or {}

    if name not in schema_by_name:
        return False, [f"unknown_tool:{name}"]

    params = schema_by_name[name]
    required = params.get("required") or []
    props = params.get("properties") or {}
    for req_k in required:
        if req_k not in args or args[req_k] is None or args[req_k] == "":
            errors.append(f"missing_required:{req_k}")

    for k, v in args.items():
        if props and k not in props and params.get("additionalProperties") is False:
            errors.append(f"unexpected_arg:{k}")
        if k in props:
            pspec = props[k]
            ptype = pspec.get("type")
            # XML <parameter=uid>1</parameter> coerces numeric strings to int/float;
            # when schema expects string, treat scalar primitives as string-coercible.
            eff_v = str(v) if (ptype == "string" and isinstance(v, (int, float, bool))) else v
            enum_vals = pspec.get("enum")
            if enum_vals is not None and eff_v not in enum_vals:
                errors.append(f"invalid_enum:{k}={v}")
            if ptype == "string" and not isinstance(eff_v, str):
                errors.append(f"type_mismatch:{k}:expected_string")
            elif ptype == "integer" and (isinstance(v, bool) or not isinstance(v, int)):
                errors.append(f"type_mismatch:{k}:expected_integer")
            elif ptype == "boolean" and not isinstance(v, bool):
                errors.append(f"type_mismatch:{k}:expected_boolean")
            elif ptype == "array" and not isinstance(v, list):
                errors.append(f"type_mismatch:{k}:expected_array")

    return len(errors) == 0, errors


def _normalize_arg_val(v: Any) -> str:
    if isinstance(v, (dict, list)):
        return json.dumps(v, sort_keys=True, ensure_ascii=False).strip().lower()
    return str(v).strip().lower()


def compute_arg_f1(pred_args: dict[str, Any], gold_args: dict[str, Any]) -> float:
    """Compute exact key-value F1 between predicted and ground-truth tool arguments."""
    if not gold_args and not pred_args:
        return 1.0
    if not gold_args or not pred_args:
        return 0.0
    pred_items = {(k, _normalize_arg_val(v)) for k, v in pred_args.items() if v is not None and v != ""}
    gold_items = {(k, _normalize_arg_val(v)) for k, v in gold_args.items() if v is not None and v != ""}
    if not gold_items and not pred_items:
        return 1.0
    if not gold_items or not pred_items:
        return 0.0
    overlap = len(pred_items & gold_items)
    prec = overlap / len(pred_items)
    rec = overlap / len(gold_items)
    if prec + rec == 0.0:
        return 0.0
    return 2.0 * prec * rec / (prec + rec)


def score_completion(
    completion_text: str,
    tools: list[dict[str, Any]],
    ground_truth: dict[str, Any],
) -> dict[str, Any]:
    """Deterministic verifiable reward for a single assistant decision point.

    `ground_truth` keys:
      - `is_no_tool`: bool
      - `expected_tool`: str | None
      - `expected_action`: str | None (optional sub-action like 'create', 'list', 'delete')
      - `expected_args`: dict[str, Any] (gold arguments for first tool call)
      - `max_calls`: int (default 1)
    """
    visible, had_leak = strip_thinking_blocks(completion_text)
    calls, residual, parse_err = parse_tool_calls(completion_text)
    is_no_tool = bool(ground_truth.get("is_no_tool", False))
    expected_tool = ground_truth.get("expected_tool")
    expected_action = ground_truth.get("expected_action")
    expected_args = ground_truth.get("expected_args") or {}
    max_calls = int(ground_truth.get("max_calls", 1))

    reward = 0.0
    flags: list[str] = []

    if had_leak:
        reward -= 1.5
        flags.append("think_or_control_leak")
    if parse_err:
        reward -= 0.75
        flags.append("tool_parse_error")

    if is_no_tool:
        tool_name_ok = len(calls) == 0
        schema_ok = len(calls) == 0
        action_ok = len(calls) == 0
        arg_f1 = 1.0 if len(calls) == 0 else 0.0
        single_call_ok = len(calls) == 0
        non_empty_ok = len(residual.strip()) >= 2

        if tool_name_ok:
            reward += 1.0
        else:
            reward -= 1.0
            flags.append(f"spurious_tool_call:{len(calls)}")
        if non_empty_ok:
            reward += 0.5
        else:
            reward -= 0.75
            flags.append("empty_response")
        # Mild conciseness guard against runaway rambling (>1200 chars on a simple reply)
        if len(residual) > 1500:
            reward -= 0.2
            flags.append("verbose_reply")

        passed = tool_name_ok and non_empty_ok and not had_leak and not parse_err
        return {
            "reward": round(reward, 4),
            "passed": passed,
            "is_no_tool": True,
            "tool_name_ok": tool_name_ok,
            "schema_ok": schema_ok,
            "action_ok": action_ok,
            "arg_f1": round(arg_f1, 4),
            "single_call_ok": single_call_ok,
            "had_leak": had_leak,
            "num_calls": len(calls),
            "flags": flags,
        }

    # Tool-calling turn
    if not calls:
        reward -= 1.25
        flags.append("missing_tool_call")
        return {
            "reward": round(reward, 4),
            "passed": False,
            "is_no_tool": False,
            "tool_name_ok": False,
            "schema_ok": False,
            "action_ok": False,
            "arg_f1": 0.0,
            "single_call_ok": False,
            "had_leak": had_leak,
            "num_calls": 0,
            "flags": flags,
        }

    first = calls[0]
    tool_name_ok = (expected_tool is None) or (first["name"] == expected_tool)
    if tool_name_ok:
        reward += 0.75
    else:
        reward -= 0.75
        flags.append(f"wrong_tool:{first['name']}!=expected:{expected_tool}")

    schema_ok, schema_errs = validate_tool_call_schema(first, tools)
    if schema_ok:
        reward += 0.5
    else:
        reward -= 0.5
        flags.extend(schema_errs[:3])

    pred_args = first.get("arguments") or {}
    if expected_action is not None:
        pred_act = str(pred_args.get("action") or "").strip().lower()
        action_ok = pred_act == str(expected_action).strip().lower()
        if action_ok:
            reward += 0.5
        else:
            reward -= 0.5
            flags.append(f"wrong_action:{pred_act}!=expected:{expected_action}")
    else:
        action_ok = tool_name_ok

    arg_f1 = compute_arg_f1(pred_args, expected_args) if expected_args else (1.0 if schema_ok else 0.0)
    reward += 0.75 * arg_f1

    over_calls = max(0, len(calls) - max_calls)
    single_call_ok = over_calls == 0
    if single_call_ok:
        reward += 0.25
    else:
        reward -= 0.5 * over_calls
        flags.append(f"extra_calls:{over_calls}")

    passed = tool_name_ok and schema_ok and action_ok and single_call_ok and not had_leak and not parse_err
    if passed and arg_f1 >= 0.8:
        reward += 0.5

    return {
        "reward": round(reward, 4),
        "passed": passed,
        "is_no_tool": False,
        "tool_name_ok": tool_name_ok,
        "schema_ok": schema_ok,
        "action_ok": action_ok,
        "arg_f1": round(arg_f1, 4),
        "single_call_ok": single_call_ok,
        "had_leak": had_leak,
        "num_calls": len(calls),
        "flags": flags,
    }
