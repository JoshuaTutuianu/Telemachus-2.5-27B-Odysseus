"""Unit tests for scripts/rl/tool_verifier.py."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts" / "rl"))
import tool_verifier as tv  # noqa: E402


SAMPLE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "manage_notes",
            "parameters": {
                "type": "object",
                "required": ["action"],
                "properties": {
                    "action": {"type": "string", "enum": ["create", "list", "delete"]},
                    "title": {"type": "string"},
                    "limit": {"type": "integer"},
                },
                "additionalProperties": False,
            },
        },
    }
]


def test_parse_json_and_xml_tool_calls() -> None:
    json_out = '<think>need note</think><tool_call>{"name": "manage_notes", "arguments": {"action": "create", "title": "Milk"}}</tool_call>'
    calls, residual, err = tv.parse_tool_calls(json_out)
    assert not err
    assert residual == ""
    assert calls == [{"name": "manage_notes", "arguments": {"action": "create", "title": "Milk"}}]

    xml_out = "<tool_call><function=manage_notes><parameter=action>list</parameter><parameter=limit>5</parameter></function></tool_call>"
    calls2, residual2, err2 = tv.parse_tool_calls(xml_out)
    assert not err2
    assert calls2 == [{"name": "manage_notes", "arguments": {"action": "list", "limit": 5}}]


def test_strip_thinking_blocks_detects_leaks() -> None:
    vis, leak = tv.strip_thinking_blocks("<think>hidden</think>Hello world.<|im_end|>")
    assert vis == "Hello world." and not leak

    vis2, leak2 = tv.strip_thinking_blocks("<think>unclosed reasoning")
    assert leak2 is True

    vis3, leak3 = tv.strip_thinking_blocks("Done.<|im_end|>Extra leaked text")
    assert leak3 is True


def test_validate_tool_call_schema() -> None:
    ok, errs = tv.validate_tool_call_schema({"name": "manage_notes", "arguments": {"action": "create", "title": "A"}}, SAMPLE_TOOLS)
    assert ok and errs == []

    # XML-coerced numeric string for a string-typed field (e.g., title=123) must pass
    ok_str_num, errs_str_num = tv.validate_tool_call_schema({"name": "manage_notes", "arguments": {"action": "create", "title": 123}}, SAMPLE_TOOLS)
    assert ok_str_num and errs_str_num == []

    ok2, errs2 = tv.validate_tool_call_schema({"name": "manage_notes", "arguments": {"action": "bogus", "limit": "five"}}, SAMPLE_TOOLS)
    assert not ok2
    assert any("invalid_enum" in e for e in errs2)
    assert any("type_mismatch" in e for e in errs2)


def test_score_completion_tool_and_no_tool() -> None:
    gt_tool = {
        "is_no_tool": False,
        "expected_tool": "manage_notes",
        "expected_action": "create",
        "expected_args": {"action": "create", "title": "Milk"},
        "max_calls": 1,
    }
    good = '<tool_call>{"name": "manage_notes", "arguments": {"action": "create", "title": "Milk"}}</tool_call>'
    s_good = tv.score_completion(good, SAMPLE_TOOLS, gt_tool)
    assert s_good["passed"] is True
    assert s_good["arg_f1"] == 1.0
    assert s_good["reward"] == 3.25

    dup = good + "\n" + good
    s_dup = tv.score_completion(dup, SAMPLE_TOOLS, gt_tool)
    assert s_dup["passed"] is False
    assert s_dup["single_call_ok"] is False
    assert s_dup["reward"] < s_good["reward"]

    gt_notool = {"is_no_tool": True, "expected_tool": None, "expected_action": None, "expected_args": {}, "max_calls": 0}
    s_nt = tv.score_completion("Here is your answer.", SAMPLE_TOOLS, gt_notool)
    assert s_nt["passed"] is True
    assert s_nt["reward"] == 1.5

    s_spurious = tv.score_completion(good, SAMPLE_TOOLS, gt_notool)
    assert s_spurious["passed"] is False
    assert s_spurious["reward"] < 0.0
