"""Unit and regression tests for RL rollout scoring and logprob parity math."""

from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts" / "rl"))
import check_logprob_parity as clp  # noqa: E402
import run_local_rollouts as rlr  # noqa: E402


def _make_turn_result(
    final_response: str = "Done.",
    tool_calls=None,
    tool_outputs=None,
    exception=None,
    errors=None,
):
    return {
        "final_response": final_response,
        "tool_calls": tool_calls or [],
        "tool_outputs": tool_outputs or [],
        "exception": exception,
        "errors": errors or [],
        "model_request_snapshots": [{"messages": []}],
    }


def test_score_rollout_strict_pass() -> None:
    task = {
        "task_id": "t1",
        "family": "notes",
        "turns": [
            {
                "prompt": "Create a note",
                "expected_tools": ["notes"],
                "expected_action_any": ["create"],
                "must_contain_any": ["created"],
                "max_tool_calls": 1,
            }
        ],
    }
    res = _make_turn_result(
        final_response="Created note #note-abcdef12.",
        tool_calls=[{"tool": "manage_notes", "command": '{"action":"create","title":"Milk"}'}],
        tool_outputs=[{"tool": "manage_notes", "exit_code": 0, "output": "id=#note-abcdef12"}],
    )
    score = rlr.score_rollout(task, [res], seeded_ids=[])
    assert score["passed_strict"] is True
    assert score["passed_lenient"] is True
    assert score["extra_tool_calls"] == 0
    assert score["invented_ids"] == 0
    assert score["think_leaks"] == 0
    # 0.5 tool + 0.25 exec + 0.5 arg + 1.0 strict bonus = 2.25
    assert math.isclose(score["reward"], 2.25, abs_tol=1e-4)


def test_score_rollout_penalizes_unexecuted_turns_after_timeout() -> None:
    task = {
        "task_id": "t2",
        "family": "calendar",
        "turns": [
            {"prompt": "T1", "expected_tools": ["calendar"], "max_tool_calls": 1},
            {"prompt": "T2", "expected_tools": ["calendar"], "max_tool_calls": 1},
            {"prompt": "T3", "expected_tools": ["calendar"], "max_tool_calls": 1},
        ],
    }
    t1_timeout = _make_turn_result(final_response="", exception="ReadTimeout")
    score = rlr.score_rollout(task, [t1_timeout], seeded_ids=[])
    assert score["passed_strict"] is False
    assert score["passed_lenient"] is False
    assert score["timeouts"] == 1
    assert len(score["per_turn"]) == 3
    assert score["per_turn"][1]["flags"] == ["unexecuted_turn"]
    assert score["per_turn"][2]["flags"] == ["unexecuted_turn"]
    # Early abort must be penalized heavily (including -3.0 for 2 unexecuted turns)
    assert score["reward"] <= -6.0


def test_score_rollout_catches_invented_id_and_think_leak() -> None:
    task = {
        "task_id": "t3",
        "family": "notes",
        "turns": [{"prompt": "Check", "expected_tools": ["notes"], "max_tool_calls": 1}],
    }
    res = _make_turn_result(
        final_response="<think>secret</think> Updated #note-deadbeef99.",
        tool_calls=[{"tool": "manage_notes", "command": '{"action":"list"}'}],
        tool_outputs=[{"tool": "manage_notes", "exit_code": 0, "output": "empty"}],
    )
    score = rlr.score_rollout(task, [res], seeded_ids=[])
    assert score["think_leaks"] == 1
    assert score["invented_ids"] == 1
    assert score["passed_strict"] is False


def test_summarize_diffs_exact_zero_and_schulman_k3_nonnegative() -> None:
    zero = clp.summarize_diffs([-0.5, -1.2, -0.05], [-0.5, -1.2, -0.05], [1, 1, 1])
    assert zero["n_tokens"] == 3
    assert zero["mean_abs_diff"] == 0.0
    assert zero["kl_schulman_k3"] == 0.0
    assert zero["ratio_outside_0.8_1.2"] == 0.0
    assert zero["top1_match_confident_gt90"] == 1.0

    # Non-zero diffs: Schulman k3 must always be >= 0
    shifted = clp.summarize_diffs([-1.0, -2.0, -0.05], [-0.5, -2.8, -0.55], [1, 0, 1])
    assert shifted["kl_schulman_k3"] >= 0.0
    assert shifted["ratio_outside_0.8_1.2"] == 1.0
    assert clp.summarize_diffs([], [], []) == {"n_tokens": 0}


def test_split_think_tokens_handles_present_and_absent_think_end() -> None:
    # With </think> id=99 present
    (tg, tn, th), (pg, pn, ph) = clp.split_think_tokens(
        comp_ids=[10, 99, 20, 30],
        gguf_lps=[-0.1, -0.2, -0.3, -0.4],
        nf4_lps=[-0.1, -0.2, -0.3, -0.4],
        hits=[1, 1, 1, 0],
        think_end_id=99,
    )
    assert len(tg) == 2 and len(pg) == 2

    # Without </think> present -> all tokens go to post_think, not think
    (tg2, _, _), (pg2, _, _) = clp.split_think_tokens(
        comp_ids=[10, 20, 30],
        gguf_lps=[-0.1, -0.2, -0.3],
        nf4_lps=[-0.1, -0.2, -0.3],
        hits=[1, 1, 1],
        think_end_id=99,
    )
    assert len(tg2) == 0 and len(pg2) == 3
