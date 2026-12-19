"""Unit and regression tests for scripts/p1/build_sft_corpus.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts" / "p1"))
import build_sft_corpus as bsc  # noqa: E402


def test_sanitize_text_redacts_pii_and_footers() -> None:
    raw = (
        "Host 100.75.62.38 and LAN 192.168.1.50 at /home/josh/secret.txt "
        "key sk-1234567890abcdef1234 and hf_abcdef1234567890abcd for pewds. "
        "External operation send_email reported success; any external change it made was not independently verified."
    )
    cleaned = bsc.sanitize_text(raw)
    assert "100.75.62.38" not in cleaned
    assert "192.168.1.50" not in cleaned
    assert "/home/josh/" not in cleaned
    assert "sk-1234567890" not in cleaned
    assert "hf_abcdef" not in cleaned
    assert "pewds" not in cleaned.lower()
    assert "not independently verified" not in cleaned
    assert "[REDACTED_TOKEN]" in cleaned
    assert "/workspace/secret.txt" in cleaned
    assert not bsc.PII_AUDIT_RE.search(cleaned)


def test_sanitize_obj_nested() -> None:
    obj = {"a": "/home/alice/x", "b": ["192.168.0.1", 42, None]}
    out = bsc.sanitize_obj(obj)
    assert out == {"a": "/workspace/x", "b": ["127.0.0.1", 42, None]}


def test_build_training_messages_appends_final_response_without_duplicating() -> None:
    ep = {
        "turns": [
            {
                "prompt": "Create a note",
                "final_response": "Created note #note-abc123.",
                "model_request_snapshots": [
                    {
                        "tools": [{"type": "function", "function": {"name": "manage_notes"}}],
                        "messages": [
                            {"role": "system", "content": "System prompt"},
                            {"role": "user", "content": "Create a note"},
                            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "manage_notes", "arguments": "{}"}}]},
                            {"role": "tool", "tool_call_id": "c1", "name": "manage_notes", "content": "ok"},
                        ],
                    }
                ],
            }
        ]
    }
    msgs, tools = bsc.build_training_messages(ep)
    assert len(tools) == 1
    assert msgs[-1] == {"role": "assistant", "content": "Created note #note-abc123."}

    # If last message already matches final_response, do not duplicate
    ep["turns"][0]["model_request_snapshots"][0]["messages"].append(
        {"role": "assistant", "content": "Created note #note-abc123."}
    )
    msgs2, _ = bsc.build_training_messages(ep)
    assert len(msgs2) == len(msgs)


def test_build_training_messages_empty_snapshots() -> None:
    msgs, tools = bsc.build_training_messages({"turns": [{"prompt": "hi", "model_request_snapshots": []}]})
    assert msgs == [] and tools == []


def test_build_per_turn_unstripped_records_recovers_earlier_tool_calls() -> None:
    ep = {
        "turns": [
            {
                "prompt": "Create event",
                "final_response": "Created.",
                "model_request_snapshots": [
                    {
                        "tools": [{"type": "function", "function": {"name": "manage_calendar"}}],
                        "messages": [
                            {"role": "system", "content": "Sys"},
                            {"role": "user", "content": "Create event"},
                            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "manage_calendar", "arguments": {"action": "create_event"}}}]},
                            {"role": "tool", "tool_call_id": "c1", "name": "manage_calendar", "content": "ok"},
                        ],
                    }
                ],
            },
            {
                "prompt": "Delete event",
                "final_response": "Deleted.",
                "model_request_snapshots": [
                    {
                        "tools": [{"type": "function", "function": {"name": "manage_calendar"}}],
                        "messages": [
                            {"role": "system", "content": "Sys"},
                            {"role": "user", "content": "Create event"},
                            {"role": "assistant", "content": "Created."},
                            {"role": "user", "content": "Delete event"},
                            {"role": "assistant", "content": "", "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "manage_calendar", "arguments": {"action": "delete_event"}}}]},
                            {"role": "tool", "tool_call_id": "c2", "name": "manage_calendar", "content": "ok"},
                        ],
                    }
                ],
            },
        ]
    }
    recs = bsc.build_per_turn_unstripped_records(ep)
    assert len(recs) == 2
    # Turn 0 record recovers the Turn 0 tool call that was stripped in Turn 1!
    assert any(m.get("tool_calls") for m in recs[0][1])
    assert any(m.get("tool_calls") for m in recs[1][1])


def test_stratified_split_zero_overlap_and_small_families() -> None:
    examples = []
    # 20 items in calendar, 2 items in tiny_fam, 5 items in medium_fam
    for i in range(20):
        examples.append({"task_id": f"cal_{i}", "family": "calendar"})
    for i in range(2):
        examples.append({"task_id": f"tiny_{i}", "family": "tiny_fam"})
    for i in range(5):
        examples.append({"task_id": f"med_{i}", "family": "medium_fam"})

    splits = bsc.stratified_split(examples, seed=42)
    train_ids = {r["task_id"] for r in splits["train"]}
    val_ids = {r["task_id"] for r in splits["val"]}
    test_ids = {r["task_id"] for r in splits["test"]}

    assert len(train_ids & val_ids) == 0
    assert len(train_ids & test_ids) == 0
    assert len(val_ids & test_ids) == 0
    assert len(train_ids | val_ids | test_ids) == 27
    # tiny_fam (n=2) goes entirely to train
    assert {"tiny_0", "tiny_1"}.issubset(train_ids)
    # medium_fam (n=5) gets 3 train, 1 val, 1 test
    assert sum(1 for r in splits["val"] if r["family"] == "medium_fam") == 1
    assert sum(1 for r in splits["test"] if r["family"] == "medium_fam") == 1


def test_cli_end_to_end_filters_leaks_and_banners(tmp_path: Path, monkeypatch) -> None:
    verified = tmp_path / "verified.jsonl"
    out_dir = tmp_path / "out"
    good_ep = {
        "task_id": "t_good_1",
        "family": "notes",
        "turns": [
            {
                "prompt": "Save a reminder about milk",
                "final_response": "Saved your note.",
                "model_request_snapshots": [
                    {
                        "tools": [],
                        "messages": [
                            {"role": "system", "content": "You are helpful."},
                            {"role": "user", "content": "Save a reminder about milk"},
                        ],
                    }
                ],
            }
        ],
    }
    leak_ep = json.loads(json.dumps(good_ep))
    leak_ep["task_id"] = "t_leak"
    leak_ep["turns"][0]["final_response"] = "<think>oops</think> Saved."

    banner_ep = json.loads(json.dumps(good_ep))
    banner_ep["task_id"] = "t_banner"
    banner_ep["turns"][0]["final_response"] = "Unsupported execution claims were omitted. Saved."

    verified.write_text(
        "\n".join(json.dumps(x) for x in [good_ep, leak_ep, banner_ep]) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["build_sft_corpus.py", "--verified", str(verified), "--rejected", str(tmp_path / "none.jsonl"), "--out-dir", str(out_dir)],
    )
    bsc.main()
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["total_clean_out"] == 1
    assert manifest["dropped_counts"]["think_leak"] == 1
    assert manifest["dropped_counts"]["odysseus_error_banner"] == 1
    assert manifest["dedupe_and_leak_report"]["think_leaks_remaining"] == 0
