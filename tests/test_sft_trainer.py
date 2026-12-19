"""Unit and gradient-parity tests for scripts/p2/train_telemachus_sft.py."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts" / "p2"))
import train_telemachus_sft as sft  # noqa: E402


class FakeCharTokenizer:
    """Deterministic character-level ChatML tokenizer for CPU unit tests."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, tools=None, **kwargs):
        parts = []
        for m in messages:
            parts.append(f"<|im_start|>{m['role']}\n{m.get('content', '')}<|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
        return "".join(parts)

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        ids = [ord(ch) % 256 for ch in text]
        offsets = [(i, i + 1) for i in range(len(text))]
        out = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = offsets
        return out


def _make_tiny_lm(vocab_size: int = 32, hidden_size: int = 16):
    torch = pytest.importorskip("torch")
    nn = torch.nn

    class TinyCausalLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(vocab_size, hidden_size)
            self.proj = nn.Linear(hidden_size, hidden_size)
            self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
            self.model = self

        def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
            h = torch.tanh(self.proj(self.embed(input_ids)))
            return SimpleNamespace(last_hidden_state=h)

    return TinyCausalLM()


def test_normalize_messages_converts_mid_system_and_parses_tool_args() -> None:
    msgs = [
        {"role": "system", "content": "Initial system"},
        {"role": "user", "content": "Hello"},
        {"role": "system", "content": "Mid-convo reminder"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "1", "type": "function", "function": {"name": "manage_notes", "arguments": '{"action":"list"}'}}
            ],
        },
        {"role": "tool", "tool_call_id": "1", "name": "manage_notes", "content": "[]"},
    ]
    out = sft.normalize_messages_for_template(msgs)
    assert out[0]["role"] == "system"
    assert out[2]["role"] == "user"
    assert out[3]["tool_calls"][0]["function"]["arguments"] == {"action": "list"}
    assert out[4]["tool_call_id"] == "1"

    # Malformed string arguments must coerce to {} so Jinja `| items` never crashes
    bad = [{"role": "assistant", "content": "", "tool_calls": [{"id": "2", "type": "function", "function": {"name": "x", "arguments": "{broken"}}]}]
    assert sft.normalize_messages_for_template(bad)[0]["tool_calls"][0]["function"]["arguments"] == {}


def test_encode_assistant_only_masks_non_assistant_tokens() -> None:
    tok = FakeCharTokenizer()
    msgs = [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "USR1"},
        {"role": "assistant", "content": "ANS1"},
        {"role": "user", "content": "USR2"},
        {"role": "assistant", "content": "ANS2"},
    ]
    ids, labels = sft.encode_assistant_only(tok, [], msgs, max_seq_len=512)
    rendered = tok.apply_chat_template(msgs)
    assert len(ids) == len(labels) == len(rendered)

    supervised_chars = "".join(rendered[i] for i, lab in enumerate(labels) if lab != -100)
    assert "SYS" not in supervised_chars
    assert "USR1" not in supervised_chars
    assert "USR2" not in supervised_chars
    assert "ANS1" in supervised_chars
    assert "ANS2" in supervised_chars
    assert supervised_chars == "ANS1<|im_end|>\nANS2<|im_end|>\n"

    # Masking stripped assistant turn ordinal 0 keeps only ANS2 supervised
    ids_m, labels_m = sft.encode_assistant_only(tok, [], msgs, max_seq_len=512, skip_assistant_ordinals={0})
    sup_m = "".join(rendered[i] for i, lab in enumerate(labels_m) if lab != -100)
    assert sup_m == "ANS2<|im_end|>\n"

    # find_stripped_assistant_turn_indices identifies stripped historical turns but keeps post-tool turns
    ep_msgs = [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "Add event"},
        {"role": "assistant", "content": "Added."},
        {"role": "user", "content": "Delete event"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "function": {"name": "manage_calendar", "arguments": {}}}]},
        {"role": "tool", "tool_call_id": "1", "name": "manage_calendar", "content": "ok"},
        {"role": "user", "content": "UNTRUSTED SOURCE DATA\nwrapper"},
        {"role": "assistant", "content": "Deleted."},
    ]
    assert sft.find_stripped_assistant_turn_indices(ep_msgs, family="calendar") == {0}
    assert sft.find_stripped_assistant_turn_indices(ep_msgs, family="general") == set()


def test_encode_assistant_only_respects_max_seq_len() -> None:
    tok = FakeCharTokenizer()
    msgs = [
        {"role": "user", "content": "A" * 50},
        {"role": "assistant", "content": "B" * 50},
    ]
    ids, labels = sft.encode_assistant_only(tok, [], msgs, max_seq_len=40)
    assert len(ids) == 40
    assert len(labels) == 40


def test_chunked_lm_head_ce_matches_naive_forward_and_backward() -> None:
    torch = pytest.importorskip("torch")
    F = torch.nn.functional
    torch.manual_seed(0)
    n, d, v = 23, 12, 40
    h1 = torch.randn(n, d, requires_grad=True)
    h2 = h1.detach().clone().requires_grad_(True)
    y = torch.randint(0, v, (n,))
    w = torch.randn(v, d)

    loss_chunked = sft.ChunkedLMHeadCE.apply(h1, y, w, 7)
    loss_naive = F.cross_entropy(F.linear(h2, w).float(), y, reduction="mean")

    assert torch.allclose(loss_chunked, loss_naive, atol=1e-5, rtol=1e-5)

    loss_chunked.backward()
    loss_naive.backward()
    assert torch.allclose(h1.grad, h2.grad, atol=1e-5, rtol=1e-5)


def test_compute_sft_loss_cpu_and_zero_supervised_guard() -> None:
    torch = pytest.importorskip("torch")
    torch.manual_seed(1)
    model = _make_tiny_lm(vocab_size=32, hidden_size=16)
    ids = [1, 2, 3, 4, 5, 6]
    labels = [-100, -100, 3, 4, 5, -100]
    loss, n_sup = sft.compute_sft_loss(model, ids, labels, ce_chunk=2, device="cpu")
    assert n_sup == 3
    assert loss.item() > 0.0
    loss.backward()
    assert model.proj.weight.grad is not None

    # All masked -> n_sup == 0 and 0 loss
    loss0, n0 = sft.compute_sft_loss(model, ids, [-100] * len(ids), ce_chunk=2, device="cpu")
    assert n0 == 0
    assert loss0.item() == 0.0
