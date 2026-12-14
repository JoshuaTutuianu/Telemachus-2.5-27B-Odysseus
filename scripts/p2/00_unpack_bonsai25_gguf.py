#!/usr/bin/env python3
"""Stream-unpack + inverse-Hadamard-rotate Ternary-Bonsai-2.5-27B-PTQ1_0.gguf
into sharded BF16 HF Qwen3_5ForCausalLM safetensors at `<OUT_DIR>`.

Memory-safe: unpacks one tensor at a time (<2 GB host RAM, <2 GB VRAM).

What it writes, and where the data comes from
--------------------------------------------
- `config.json` is generated directly from the GGUF metadata
  (`general.architecture`, `prism.hadamard.*`, `qwen35.*` fields). No download.
- `model-*.safetensors` shards + `model.safetensors.index.json` are produced by
  decoding the `PTQ1_0` ternary blocks and applying the inverse Hadamard rotation
  recorded in the GGUF. No download.
- Tokenizer assets (`tokenizer.json`, `tokenizer_config.json`,
  `chat_template.jinja`, `generation_config.json`) are copied from a local
  snapshot directory (`--tokenizer-dir`). If that directory is not supplied the
  script looks next to the GGUF, then in `--base-model-dir`. Only when the files
  are still missing AND `--allow-download` is passed does it fetch them from the
  public base-model repo. So a fully local unpack needs no network access.

Examples
--------
    python 00_unpack_bonsai25_gguf.py \
        --gguf <BASE_GGUF> \
        --out-dir <WORKDIR>/base-unpacked-2.5 \
        --gguf-py <WORKDIR>/tools/prism-llama.cpp/gguf-py

    # fully offline, tokenizer snapshot supplied explicitly
    python 00_unpack_bonsai25_gguf.py --gguf <BASE_GGUF> --out-dir <OUT_DIR> \
        --gguf-py <GGUF_PY> --tokenizer-dir <TOKENIZER_DIR>
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

GGUF_REPO = "prism-ml/Ternary-Bonsai-2.5-27B-GGUF"
GGUF_FILE = "Ternary-Bonsai-2.5-27B-PTQ1_0.gguf"
TOKENIZER_REPO = "prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit"
TOKENIZER_FILES = [
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "generation_config.json",
]

SHARD_MAX_BYTES = 4_500_000_000


def build_hadamard_matrix(n: int, device: torch.device) -> torch.Tensor:
    h = torch.tensor([[1.0]], dtype=torch.float32, device=device)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    h = h / math.sqrt(n)
    return h


def unpack_ptq1_0_to_fp32_gpu(raw: bytes, shape: tuple[int, int], device: torch.device) -> torch.Tensor:
    rows, width = shape
    if rows <= 0 or width <= 0 or width % 128 != 0:
        raise ValueError(f"Invalid PTQ1_0 shape {shape}")
    blocks = rows * width // 128
    if len(raw) != blocks * 28:
        raise ValueError(f"Raw length {len(raw)} != expected {blocks * 28} for {shape}")

    data = np.frombuffer(raw, dtype=np.uint8).reshape(blocks, 28)
    scales = data[:, 26:28].copy().view("<f2").reshape(rows, width // 128)
    if not np.isfinite(scales).all():
        raise ValueError("Non-finite quantization scale in PTQ1_0")

    out = torch.empty((rows, width), dtype=torch.float32, device="cpu")
    chunk_rows = 8192
    blocks_per_row = width // 128
    for r0 in range(0, rows, chunk_rows):
        r1 = min(r0 + chunk_rows, rows)
        b0, b1 = r0 * blocks_per_row, r1 * blocks_per_row
        d_chunk = torch.from_numpy(data[b0:b1, :26].copy()).to(device=device, dtype=torch.int32)
        s_chunk = torch.from_numpy(scales[r0:r1].astype(np.float32)).to(device=device)

        pieces = []
        for lo, hi, count in [(0, 16, 5), (16, 24, 5), (24, 26, 4)]:
            packed = d_chunk[:, lo:hi]
            for trit in range(count):
                rem = (packed * (3**trit)) & 255
                pieces.append((rem * 3) >> 8)
        codes = torch.cat(pieces, dim=1).reshape(r1 - r0, blocks_per_row, 128)
        vals = (codes.to(torch.float32) - 1.0) * s_chunk.unsqueeze(-1)
        out[r0:r1] = vals.reshape(r1 - r0, width).cpu()
        del d_chunk, s_chunk, pieces, codes, vals
    return out


def inverse_hadamard_inplace(w: torch.Tensor, h_mat: torch.Tensor, signs_gpu: torch.Tensor, device: torch.device) -> torch.Tensor:
    rows, width = w.shape
    block = h_mat.shape[0]
    assert width % block == 0 and signs_gpu.shape[0] == width
    out = torch.empty((rows, width), dtype=torch.bfloat16, device="cpu")
    chunk_rows = 4096
    for r0 in range(0, rows, chunk_rows):
        r1 = min(r0 + chunk_rows, rows)
        chunk = w[r0:r1].to(device=device, dtype=torch.float32)
        chunk = (chunk.reshape(-1, block) @ h_mat).reshape(r1 - r0, width)
        chunk.mul_(signs_gpu)
        out[r0:r1] = chunk.to(torch.bfloat16).cpu()
        del chunk
    return out


def parse_args() -> argparse.Namespace:
    here = Path(__file__).resolve().parent
    workspace = here.parent
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", default=str(workspace / "gguf-base" / GGUF_FILE),
                    help="path to the base PTQ1_0 GGUF (downloaded only if missing and --allow-download)")
    ap.add_argument("--out-dir", default=str(workspace / "base-unpacked-2.5"),
                    help="output directory for the unpacked HF model")
    ap.add_argument("--gguf-py", default=str(workspace / "tools" / "prism-llama.cpp" / "gguf-py"),
                    help="path to the llama.cpp gguf-py package (provides GGUFReader)")
    ap.add_argument("--tokenizer-dir", default="",
                    help="local directory holding the tokenizer assets; tried before any download")
    ap.add_argument("--base-model-dir", default=str(workspace / "base-model"),
                    help="fallback directory scanned for tokenizer assets")
    ap.add_argument("--hf-cache", default=str(workspace / "hf_cache"),
                    help="Hugging Face cache directory (used only when downloading is allowed)")
    ap.add_argument("--allow-download", action="store_true",
                    help="permit fetching the GGUF/tokenizer from the public repo if not found locally")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    t_start = time.time()

    gguf_path = Path(args.gguf)
    out_dir = Path(args.out_dir)
    gguf_py = Path(args.gguf_py)
    hf_cache = Path(args.hf_cache)
    tokenizer_dir = Path(args.tokenizer_dir) if args.tokenizer_dir else None
    base_model_dir = Path(args.base_model_dir) if args.base_model_dir else None

    out_dir.mkdir(parents=True, exist_ok=True)
    hf_cache.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(hf_cache)
    os.environ["HF_HUB_CACHE"] = str(hf_cache / "hub")

    index_path = out_dir / "model.safetensors.index.json"
    if index_path.is_file() and (out_dir / "config.json").is_file() and (out_dir / "tokenizer.json").is_file():
        print(f"[unpack-2.5] Already unpacked at {out_dir}, skipping.", flush=True)
        return

    for tmp in out_dir.glob("*-tmp.safetensors"):
        tmp.unlink()

    if not gguf_path.is_file():
        if not args.allow_download:
            raise SystemExit(f"GGUF not found: {gguf_path} (pass --allow-download to fetch it)")
        from huggingface_hub import hf_hub_download

        print(f"[download-2.5] Fetching {GGUF_REPO}/{GGUF_FILE}...", flush=True)
        gguf_path = Path(hf_hub_download(
            repo_id=GGUF_REPO, filename=GGUF_FILE,
            local_dir=str(gguf_path.parent), cache_dir=str(hf_cache / "hub"),
        ))
    print(f"[unpack-2.5] GGUF ready: {gguf_path} ({gguf_path.stat().st_size / 1024**3:.2f} GB)", flush=True)

    for fname in TOKENIZER_FILES:
        dst = out_dir / fname
        if dst.is_file():
            continue
        src = None
        for cand in (tokenizer_dir, gguf_path.parent, base_model_dir):
            if cand is not None and (cand / fname).is_file():
                src = cand / fname
                break
        if src is not None:
            shutil.copy2(src, dst)
            continue
        if not args.allow_download:
            raise SystemExit(
                f"tokenizer asset {fname} not found in --tokenizer-dir / GGUF dir / --base-model-dir; "
                "pass --allow-download to fetch it"
            )
        from huggingface_hub import hf_hub_download

        hf_hub_download(
            repo_id=TOKENIZER_REPO, filename=fname,
            local_dir=str(out_dir), cache_dir=str(hf_cache / "hub"),
        )
    print("[unpack-2.5] Tokenizer & chat_template ready.", flush=True)

    sys.path.insert(0, str(gguf_py))
    from gguf import GGUFReader

    reader = GGUFReader(str(gguf_path))
    fields = {k: v.contents() for k, v in reader.fields.items()}
    assert fields.get("general.architecture") == "qwen35", f"Unexpected arch: {fields.get('general.architecture')}"
    assert fields.get("prism.hadamard.gdn_v_grouped", False) is True, "Expected prism.hadamard.gdn_v_grouped=True"

    block = int(fields["prism.hadamard.block_size"])
    assert block == 1024, f"Unexpected Hadamard block size: {block}"
    widths = fields["prism.hadamard.sign_widths"]
    values = fields["prism.hadamard.sign_values"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[unpack-2.5] Device: {device} | Hadamard block={block} | widths={widths}", flush=True)

    h_mat = build_hadamard_matrix(block, device)
    err = (h_mat @ h_mat - torch.eye(block, device=device)).abs().max().item()
    assert err < 1e-5, f"Hadamard orthogonality check failed: {err}"

    signs_map: dict[int, torch.Tensor] = {}
    offset = 0
    for width in widths:
        arr = np.asarray(values[offset : offset + width], dtype=np.float32)
        assert len(arr) == width and np.isin(arr, [-1.0, 1.0]).all()
        signs_map[width] = torch.from_numpy(arr).to(device=device)
        offset += width
    assert offset == len(values)

    folded = set(fields["prism.hadamard.weight_names"])
    inverse = set(fields.get("prism.hadamard.inverse_weight_names", []))
    transformed = folded | inverse
    print(f"[unpack-2.5] Folded tensors: {len(folded)}, Inverse tensors: {len(inverse)}", flush=True)

    g = lambda k, default=None: fields.get("qwen35." + k, default)
    nv = int(g("ssm.time_step_rank"))
    nk = int(g("ssm.group_count"))
    hd = int(g("ssm.inner_size")) // nv
    hk = int(g("ssm.state_size"))
    n_layers = int(g("block_count"))
    full_interval = int(g("full_attention_interval", 4))
    vocab_size = int({t.name: t for t in reader.tensors}["token_embd.weight"].shape[1])

    layer_types = [
        "full_attention" if (i + 1) % full_interval == 0 else "linear_attention"
        for i in range(n_layers)
    ]

    config = {
        "architectures": ["Qwen3_5ForCausalLM"],
        "attention_bias": False,
        "attention_dropout": 0.0,
        "attn_output_gate": True,
        "bos_token_id": 248044,
        "dtype": "bfloat16",
        "eos_token_id": 248044,
        "full_attention_interval": full_interval,
        "head_dim": int(g("attention.key_length")),
        "hidden_act": "silu",
        "hidden_size": int(g("embedding_length")),
        "initializer_range": 0.02,
        "intermediate_size": int(g("feed_forward_length")),
        "layer_types": layer_types,
        "linear_conv_kernel_dim": int(g("ssm.conv_kernel")),
        "linear_key_head_dim": hk,
        "linear_num_key_heads": nk,
        "linear_num_value_heads": nv,
        "linear_value_head_dim": hd,
        "mamba_ssm_dtype": "float32",
        "max_position_embeddings": int(g("context_length")),
        "model_type": "qwen3_5_text",
        "mtp_num_hidden_layers": 1,
        "mtp_use_dedicated_embeddings": False,
        "num_attention_heads": int(g("attention.head_count")),
        "num_hidden_layers": n_layers,
        "num_key_value_heads": int(g("attention.head_count_kv")),
        "output_gate_type": "swish",
        "pad_token_id": None,
        "partial_rotary_factor": 0.25,
        "rms_norm_eps": float(g("attention.layer_norm_rms_epsilon")),
        "rope_parameters": {
            "mrope_interleaved": True,
            "mrope_section": [11, 11, 10],
            "partial_rotary_factor": 0.25,
            "rope_theta": float(g("rope.freq_base", 10000000.0)),
            "rope_type": "default",
        },
        "tie_word_embeddings": False,
        "use_cache": True,
        "vocab_size": vocab_size,
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    with torch.device("meta"):
        meta_model = Qwen3_5ForCausalLM(Qwen3_5TextConfig(**config))
    expected_shapes = {k: tuple(v.shape) for k, v in meta_model.state_dict().items()}
    del meta_model

    mapping = {
        "attn_norm.weight": "input_layernorm.weight",
        "post_attention_norm.weight": "post_attention_layernorm.weight",
        "ffn_gate.weight": "mlp.gate_proj.weight",
        "ffn_up.weight": "mlp.up_proj.weight",
        "ffn_down.weight": "mlp.down_proj.weight",
        "attn_q.weight": "self_attn.q_proj.weight",
        "attn_k.weight": "self_attn.k_proj.weight",
        "attn_v.weight": "self_attn.v_proj.weight",
        "attn_output.weight": "self_attn.o_proj.weight",
        "attn_q_norm.weight": "self_attn.q_norm.weight",
        "attn_k_norm.weight": "self_attn.k_norm.weight",
        "attn_qkv.weight": "linear_attn.in_proj_qkv.weight",
        "attn_gate.weight": "linear_attn.in_proj_z.weight",
        "ssm_alpha.weight": "linear_attn.in_proj_a.weight",
        "ssm_beta.weight": "linear_attn.in_proj_b.weight",
        "ssm_out.weight": "linear_attn.out_proj.weight",
        "ssm_norm.weight": "linear_attn.norm.weight",
        "ssm_a": "linear_attn.A_log",
        "ssm_dt.bias": "linear_attn.dt_bias",
        "ssm_conv1d.weight": "linear_attn.conv1d.weight",
    }
    global_map = {
        "output.weight": "lm_head.weight",
        "output_norm.weight": "model.norm.weight",
        "token_embd.weight": "model.embed_tokens.weight",
    }
    norm_minus_one_targets = (
        "input_layernorm.weight",
        "post_attention_layernorm.weight",
        "self_attn.q_norm.weight",
        "self_attn.k_norm.weight",
        "model.norm.weight",
    )

    def vperm(unit: int) -> np.ndarray:
        return (
            np.arange(nv * unit)
            .reshape(nv // nk, nk, unit)
            .transpose(1, 0, 2)
            .reshape(-1)
        )

    def reorder_tensor(t: torch.Tensor, stem: str) -> torch.Tensor:
        if nv == nk:
            return t
        if stem == "attn_qkv.weight":
            qk = 2 * nk * hk
            idx = torch.from_numpy(vperm(hd))
            return torch.cat([t[:qk], t[qk:][idx]], dim=0)
        if stem == "attn_gate.weight":
            idx = torch.from_numpy(vperm(hd))
            return t[idx]
        if stem in ("ssm_alpha.weight", "ssm_beta.weight", "ssm_a", "ssm_dt.bias"):
            idx = torch.from_numpy(vperm(1))
            return t[idx]
        if stem == "ssm_conv1d.weight":
            qk = 2 * nk * hk
            idx = torch.from_numpy(vperm(hd))
            return torch.cat([t[:qk], t[qk:][idx]], dim=0)
        return t

    shard_tensors: dict[str, torch.Tensor] = {}
    shard_bytes = 0
    shard_files: list[tuple[str, list[str]]] = []
    total_bytes = 0
    assigned = set()

    def flush_shard() -> None:
        nonlocal shard_tensors, shard_bytes
        if not shard_tensors:
            return
        idx = len(shard_files) + 1
        tmp_name = f"model-{idx:05d}-tmp.safetensors"
        save_file(shard_tensors, str(out_dir / tmp_name))
        shard_files.append((tmp_name, list(shard_tensors.keys())))
        print(f"  [shard {idx}] wrote {len(shard_tensors)} tensors ({shard_bytes / 1024**3:.2f} GB)", flush=True)
        shard_tensors.clear()
        shard_bytes = 0
        gc.collect()

    n_tensors = len(reader.tensors)
    for i, t in enumerate(reader.tensors, 1):
        name = t.name
        if name in global_map:
            stem = name
            target = global_map[name]
        elif name.startswith("blk."):
            _, layer, stem = name.split(".", 2)
            if stem not in mapping:
                raise ValueError(f"Unmapped tensor: {name}")
            target = f"model.layers.{layer}.{mapping[stem]}"
        else:
            raise ValueError(f"Unmapped tensor: {name}")

        if target not in expected_shapes:
            raise ValueError(f"Unexpected target {target} (from {name})")

        shape = tuple(int(n) for n in t.shape[::-1])
        tname = t.tensor_type.name

        if tname == "PTQ1_0":
            w_fp32 = unpack_ptq1_0_to_fp32_gpu(t.data.tobytes(), shape, device)
            w_fp32 = reorder_tensor(w_fp32, stem)
            if name in transformed:
                tensor = inverse_hadamard_inplace(w_fp32, h_mat, signs_map[shape[1]], device)
            else:
                tensor = w_fp32.to(torch.bfloat16)
            del w_fp32
        elif tname in ("F32", "F16", "BF16"):
            if tname == "BF16":
                tensor = torch.frombuffer(bytearray(t.data.tobytes()), dtype=torch.bfloat16).reshape(shape).to(torch.float32)
            else:
                arr = np.asarray(t.data, dtype=np.float32).copy()
                tensor = torch.from_numpy(arr)
            tensor = reorder_tensor(tensor, stem)
            if stem == "ssm_a":
                assert (tensor < 0).all().item(), f"Expected negative ssm_a in {name}"
                tensor = torch.log(-tensor)
            elif stem == "ssm_conv1d.weight":
                tensor = tensor.unsqueeze(1).contiguous()
            elif target.endswith(norm_minus_one_targets):
                tensor = tensor - 1.0
            if name in transformed:
                tensor = inverse_hadamard_inplace(tensor, h_mat, signs_map[shape[1]], device)
            elif tensor.ndim == 2:
                tensor = tensor.to(torch.bfloat16)
        else:
            raise ValueError(f"Unsupported tensor type {tname} for {name}")

        if tuple(tensor.shape) != expected_shapes[target]:
            raise ValueError(f"Shape mismatch {target}: got {tuple(tensor.shape)} != expected {expected_shapes[target]}")

        if not torch.isfinite(tensor).all().item():
            raise ValueError(f"Non-finite values in unpacked {target}")

        nbytes = tensor.numel() * tensor.element_size()
        if shard_tensors and shard_bytes + nbytes > SHARD_MAX_BYTES:
            flush_shard()

        shard_tensors[target] = tensor
        shard_bytes += nbytes
        total_bytes += nbytes
        assigned.add(target)

        if i % 100 == 0 or i == n_tensors:
            print(f"[unpack-2.5] {i}/{n_tensors} tensors processed ({time.time() - t_start:.1f}s)", flush=True)

    flush_shard()

    missing = set(expected_shapes.keys()) - assigned
    if missing:
        raise ValueError(f"Missing expected tensors: {sorted(missing)[:10]}")

    n_shards = len(shard_files)
    weight_map: dict[str, str] = {}
    for idx, (tmp_name, keys) in enumerate(shard_files, 1):
        final_name = f"model-{idx:05d}-of-{n_shards:05d}.safetensors"
        (out_dir / tmp_name).rename(out_dir / final_name)
        for k in keys:
            weight_map[k] = final_name

    index = {"metadata": {"total_size": total_bytes}, "weight_map": weight_map}
    index_path.write_text(json.dumps(index, indent=2), encoding="utf-8")
    print(f"[unpack-2.5] DONE: {len(assigned)} tensors across {n_shards} shards ({total_bytes / 1024**3:.2f} GB) in {time.time() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()