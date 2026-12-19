"""Unit tests for scripts/p1/cook_t1_rollouts.py helpers and scripts/p3/run_p3_eval.py parsers."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts" / "p1"))
sys.path.insert(0, str(ROOT / "scripts" / "p3"))
import cook_t1_rollouts as cook  # noqa: E402
import run_p3_eval as p3  # noqa: E402


def test_normalize_tool_and_expand_expected() -> None:
    assert cook.normalize_tool("mcp__email__list_emails") == "list_emails"
    assert cook.normalize_tool("mcp__memory__manage_memory") == "manage_memory"
    assert cook.normalize_tool(None) == ""

    expanded = cook.expand_expected_tools(["notes", "custom_tool"])
    assert "manage_notes" in expanded
    assert "todowrite" in expanded
    assert "custom_tool" in expanded


def test_p3_parsers_on_cached_artifacts(tmp_path: Path) -> None:
    ajax_data = [
        {
            "case": "note",
            "expected_tool": "manage_notes",
            "seconds": 1.2,
            "schema_errors": [],
            "message": {"tool_calls": [{"function": {"name": "manage_notes"}}]},
        },
        {
            "case": "calendar_ambiguous",
            "expected_tool": "manage_calendar",
            "seconds": 2.0,
            "schema_errors": [],
            "message": {"content": "Which date?"},
        },
    ]
    (tmp_path / "arm1_ajax.json").write_text(json.dumps(ajax_data), encoding="utf-8")
    res_ajax = p3.run_ajax("arm1", tmp_path)
    assert res_ajax["cases"] == 2
    assert res_ajax["schema_ok"] == 2
    assert res_ajax["native_ok"] == 2
    assert res_ajax["total_calls"] == 1

    tu_data = {
        "cases": 20,
        "native_success": 15,
        "command_contract_success": 14,
        "execution_success": 8,
        "response_quality_success": 14,
        "clean_execution_success": 8,
        "repetitive_tool_calls": 0,
        "duplicate_textual_calls": 0,
        "stream_errors": 0,
        "records": [{"tool_calls_count": 1}, {"tool_calls_count": 2}],
    }
    (tmp_path / "arm1_tool_use_20.json").write_text(json.dumps(tu_data), encoding="utf-8")
    res_tu = p3.run_tool_use("arm1", tmp_path)
    assert res_tu["qual_ok"] == 14
    assert res_tu["total_calls"] == 3

    crud_data = {
        "turns": 23,
        "native_success": 21,
        "first_action_success": 18,
        "tool_count_success": 18,
        "exact_arg_success": 15,
        "execution_success": 21,
        "stream_errors": 0,
        "think_leaks": 0,
        "total_tool_calls": 34,
    }
    (tmp_path / "arm1_crud_6wf.json").write_text(json.dumps(crud_data), encoding="utf-8")
    res_crud = p3.run_crud("arm1", tmp_path)
    assert res_crud["exec_ok"] == 21
    assert res_crud["exact_arg"] == 15
    assert res_crud["stream_err"] == 0
