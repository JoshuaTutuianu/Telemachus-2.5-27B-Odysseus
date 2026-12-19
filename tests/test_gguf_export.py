"""Unit tests for scripts/p2/export_telemachus_gguf.py."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts" / "p2"))
import export_telemachus_gguf as eg  # noqa: E402


def test_sha256_file_matches_hashlib(tmp_path: Path) -> None:
    p = tmp_path / "sample.bin"
    payload = b"telemachus-gguf-test" * 100
    p.write_bytes(payload)
    assert eg.sha256_file(p) == hashlib.sha256(payload).hexdigest()


def test_verify_gguf_passes_and_catches_shape_mismatch(tmp_path: Path, monkeypatch) -> None:
    lora_file = tmp_path / "adapter.gguf"
    base_file = tmp_path / "base.gguf"
    lora_file.write_bytes(b"fake-lora")
    base_file.write_bytes(b"fake-base")

    class FakeField:
        def __init__(self, val):
            self._v = val

        def contents(self):
            return self._v

    def make_fake_gguf(mismatch: bool = False):
        mod = ModuleType("gguf")

        class FakeReader:
            def __init__(self, path: str):
                if path.endswith("adapter.gguf"):
                    self.fields = {
                        "general.architecture": FakeField("qwen35"),
                        "adapter.lora.alpha": FakeField(16.0),
                    }
                    b_shape = (8, 999) if mismatch else (8, 5120)
                    self.tensors = [
                        SimpleNamespace(name="blk.0.attn_q.weight.lora_a", shape=(5120, 8)),
                        SimpleNamespace(name="blk.0.attn_q.weight.lora_b", shape=b_shape),
                    ]
                else:
                    self.fields = {}
                    self.tensors = [SimpleNamespace(name="blk.0.attn_q.weight", shape=(5120, 5120))]

        mod.GGUFReader = FakeReader
        return mod

    monkeypatch.setitem(sys.modules, "gguf", make_fake_gguf(mismatch=False))
    info = eg.verify_gguf(tmp_path, lora_file, base_file)
    assert info["arch"] == "qwen35"
    assert info["alpha"] == 16.0
    assert info["num_tensors"] == 2
    assert info["verified_base"]["tensors_checked"] == 2

    monkeypatch.setitem(sys.modules, "gguf", make_fake_gguf(mismatch=True))
    with pytest.raises(RuntimeError, match="Shape verification failed"):
        eg.verify_gguf(tmp_path, lora_file, base_file)
