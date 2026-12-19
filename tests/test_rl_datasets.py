"""Unit tests for RL dataset builder, GRPO advantages, and DPO/GRPO losses."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts" / "rl"))
import build_rl_datasets as brd  # noqa: E402
import train_telemachus_dpo as dpo  # noqa: E402
import train_telemachus_grpo as grpo  # noqa: E402


def _sample_episode(task_id: str, family: str = "notes"):
    return {
        "task_id": task_id,
        "family": family,
        "tools": [
            {
                "type": "function",
                "function": {"name": "manage_notes", "parameters": {"type": "object", "required": ["action"]}},
            }
        ],
        "messages": [
            {"role": "system", "content": "System"},
            {"role": "user", "content": "Create a note"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "manage_notes", "arguments": {"action": "create", "title": "X"}}}
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "name": "manage_notes", "content": "ok"},
            {"role": "assistant", "content": "Created note X."},
        ],
    }


def test_extract_decision_points_skips_stripped_historical_turns() -> None:
    stripped_ep = {
        "task_id": "cal_stripped",
        "family": "calendar",
        "is_self_anchor": False,
        "tools": [{"type": "function", "function": {"name": "manage_calendar"}}],
        "messages": [
            {"role": "system", "content": "Sys"},
            {"role": "user", "content": "Add a calendar event tomorrow"},
            # Stripped historical turn (no tool_calls, prev role is user, non-general family) -> MUST be skipped!
            {"role": "assistant", "content": "I created the event."},
            {"role": "user", "content": "Now delete it"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "manage_calendar", "arguments": {"action": "delete_event"}}}],
            },
            {"role": "tool", "tool_call_id": "c1", "name": "manage_calendar", "content": "deleted"},
            {"role": "user", "content": "UNTRUSTED SOURCE DATA\nExternal content warning"},
            {"role": "system", "content": "Do not call manage_calendar again."},
            # Genuine post-tool final answer behind Odysseus wrappers -> MUST be kept!
            {"role": "assistant", "content": "Deleted."},
        ],
    }
    pts = brd.extract_decision_points([stripped_ep])
    assert len(pts) == 2
    assert pts[0]["ground_truth"]["is_no_tool"] is False
    assert pts[0]["ground_truth"]["expected_tool"] == "manage_calendar"
    assert pts[1]["ground_truth"]["is_no_tool"] is True
    assert pts[1]["gold_assistant"]["content"] == "Deleted."


def test_extract_decision_points_and_leak_guard() -> None:
    train_eps = [_sample_episode("tr_1"), _sample_episode("leaked_val")]
    held_out = {"leaked_val"}
    pairs = brd.build_dpo_pairs(train_eps, pilot_rollouts=[], held_out_ids=held_out, seed=7)
    assert len(pairs) >= 2
    assert all(p["task_id"] not in held_out for p in pairs)
    assert all(p["chosen"] != p["rejected"] for p in pairs)

    rest = brd.build_rest_em_dataset(train_eps, pilot_rollouts=[], held_out_ids=held_out)
    assert len(rest) == 1
    assert rest[0]["source_task_id"] == "tr_1"


def test_compute_group_advantages_dr_grpo_and_grpo() -> None:
    # Zero variance -> all zeros
    assert grpo.compute_group_advantages([1.5, 1.5, 1.5, 1.5], mode="dr_grpo") == [0.0, 0.0, 0.0, 0.0]
    assert grpo.compute_group_advantages([1.5, 1.5, 1.5, 1.5], mode="grpo") == [0.0, 0.0, 0.0, 0.0]

    # Dr.GRPO centers without std division
    adv_dr = grpo.compute_group_advantages([1.0, 3.0], mode="dr_grpo")
    assert math.isclose(adv_dr[0], -1.0, abs_tol=1e-6)
    assert math.isclose(adv_dr[1], 1.0, abs_tol=1e-6)

    # Classic GRPO normalizes by std
    adv_g = grpo.compute_group_advantages([1.0, 3.0], mode="grpo")
    assert math.isclose(adv_g[0], -1.0, abs_tol=1e-5)
    assert math.isclose(adv_g[1], 1.0, abs_tol=1e-5)


def test_dpo_and_grpo_losses_torch() -> None:
    torch = pytest.importorskip("torch")
    pi_c = torch.tensor(-5.0, requires_grad=True)
    pi_r = torch.tensor(-10.0, requires_grad=True)
    loss, dpo_val, margin, acc = dpo.compute_dpo_loss_terms(pi_c, pi_r, -6.0, -9.0, n_chosen_toks=10, beta=0.1, sft_alpha=0.1)
    assert margin > 0.0
    assert acc == 1.0
    assert loss.item() > dpo_val  # includes positive sft_alpha * nll_chosen
    loss.backward()
    assert pi_c.grad < 0  # gradient pushes pi_c up
    assert pi_r.grad > 0  # gradient pushes pi_r down

    # Verify memory-halved split backward matches joint backward to 1e-5
    sc = dpo.compute_dpo_split_scalars(-5.0, -10.0, -6.0, -9.0, n_chosen_toks=10, beta=0.1, sft_alpha=0.1)
    assert math.isclose(sc["loss"], loss.item(), abs_tol=1e-5)
    assert math.isclose(sc["dpo_loss"], dpo_val, abs_tol=1e-5)
    assert math.isclose(sc["d_pi_c"], pi_c.grad.item(), abs_tol=1e-5)
    assert math.isclose(sc["d_pi_r"], pi_r.grad.item(), abs_tol=1e-5)

    # GRPO token loss: at pi == old == ref, ratio == 1.0 and k3_kl == 0.0
    old_lp = torch.tensor([-0.5, -1.0, -0.2])
    ref_lp = old_lp.clone()
    pi_lp = old_lp.clone().requires_grad_(True)
    g_loss, kl, clip_f = grpo.compute_grpo_token_loss(pi_lp, old_lp, ref_lp, advantage=1.0, clip_eps=0.2, kl_beta=0.04)
    assert math.isclose(kl, 0.0, abs_tol=1e-6)
    assert clip_f == 0.0
    assert math.isclose(g_loss.item(), -1.0, abs_tol=1e-5)
    g_loss.backward()
    assert torch.all(pi_lp.grad < 0)  # positive advantage pushes pi_lp up
