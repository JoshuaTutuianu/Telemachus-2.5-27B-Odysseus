"""Unit tests for scripts/p2/00_unpack_bonsai25_gguf.py math primitives."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

ROOT = Path(__file__).resolve().parent.parent
SPEC = importlib.util.spec_from_file_location("unpack_bonsai", ROOT / "scripts" / "p2" / "00_unpack_bonsai25_gguf.py")
assert SPEC and SPEC.loader
unpack_bonsai = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(unpack_bonsai)


def test_hadamard_matrix_is_orthogonal_and_symmetric() -> None:
    h = unpack_bonsai.build_hadamard_matrix(64, torch.device("cpu"))
    assert h.shape == (64, 64)
    assert torch.allclose(h @ h, torch.eye(64), atol=1e-5)
    assert torch.allclose(h, h.T, atol=1e-6)


def test_unpack_ptq1_0_all_zero_codes_and_validation() -> None:
    # 1 row x 128 cols -> 1 block of 28 bytes (26 trit bytes + 2 f16 scale bytes)
    # Packing all 1s (representing 0 after -1 shift) with scale 2.0:
    # Byte value 121 = 1 + 3 + 9 + 27 + 81 (5 trits of 1 in base-3? Check decoder: ((b * 3^t) & 255) * 3 >> 8)
    # With all 0 bytes, decoded codes are 0 -> (0 - 1) * scale = -scale
    scale_f16 = np.array([2.0], dtype="<f2").tobytes()
    raw = bytes([0] * 26) + scale_f16
    w = unpack_bonsai.unpack_ptq1_0_to_fp32_gpu(raw, (1, 128), torch.device("cpu"))
    assert w.shape == (1, 128)
    assert torch.allclose(w, torch.full((1, 128), -2.0))

    # Invalid shape / length must raise ValueError
    with pytest.raises(ValueError):
        unpack_bonsai.unpack_ptq1_0_to_fp32_gpu(raw, (1, 100), torch.device("cpu"))
    with pytest.raises(ValueError):
        unpack_bonsai.unpack_ptq1_0_to_fp32_gpu(b"\x00" * 10, (1, 128), torch.device("cpu"))


def test_inverse_hadamard_round_trip() -> None:
    torch.manual_seed(0)
    dev = torch.device("cpu")
    h = unpack_bonsai.build_hadamard_matrix(16, dev)
    signs = torch.tensor([1.0 if i % 2 == 0 else -1.0 for i in range(32)], dtype=torch.float32)
    x = torch.randn(4, 32, dtype=torch.float32)
    # Forward transform: multiply by signs then right-multiply by H in blocks of 16
    y = ((x * signs).reshape(-1, 16) @ h).reshape(4, 32)
    rec = unpack_bonsai.inverse_hadamard_inplace(y, h, signs, dev)
    assert rec.dtype == torch.bfloat16
    assert torch.allclose(rec.float(), x, atol=2e-2, rtol=2e-2)
