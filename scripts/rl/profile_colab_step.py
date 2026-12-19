#!/usr/bin/env python3
"""Profile Colab GPU forward/backward/chunked-CE throughput and VRAM across ce_chunk sizes.

Helps tune Telemachus SFT/RL hyperparameters for L4 (23.7 GB) and A100 (40/80 GB) without
guessing. Writes a structured JSON report with per-stage latencies and peak VRAM.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
import types
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

_P2_DIR = Path(__file__).resolve().parent.parent / "p2"
if str(_P2_DIR) not in sys.path:
    sys.path.insert(0, str(_P2_DIR))
import train_telemachus_sft as sft  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--max-seq-len", type=int, default=5632)
    parser.add_argument("--chunks", nargs="+", type=int, default=[128, 256, 512, 1024])
    parser.add_argument("--n-records", type=int, default=4)
    args = parser.parse_args()

    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    use_nf4 = vram_gb < 70.0
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=False)

    rows = [json.loads(l) for l in args.train_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    sample: list[tuple[list[int], list[int]]] = []
    t_tok = time.perf_counter()
    for r in rows:
        ids, labels = sft.encode_assistant_only(tokenizer, r.get("tools") or [], r["messages"], args.max_seq_len)
        if sum(1 for x in labels if x != -100) >= 32:
            sample.append((ids, labels))
        if len(sample) >= args.n_records:
            break
    tok_ms = round((time.perf_counter() - t_tok) * 1000.0, 2)

    load_kwargs: dict[str, Any] = {
        "dtype": torch.bfloat16,
        "attn_implementation": "sdpa",
        "device_map": {"": 0},
        "trust_remote_code": False,
    }
    if use_nf4:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    t_load = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(args.base_model, **load_kwargs)
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad = False
    if use_nf4:
        emb = model.model.embed_tokens
        emb.to("cpu")
        _orig = emb.forward
        def _cpu_emb(self, input_ids):
            return _orig(input_ids.to("cpu")).to(torch.device("cuda:0"), non_blocking=True)
        emb.forward = types.MethodType(_cpu_emb, emb)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    torch.cuda.empty_cache()
    model = get_peft_model(
        model,
        LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM", target_modules=sft.TARGET_MODULES),
    )
    load_s = round(time.perf_counter() - t_load, 2)

    chunk_results: list[dict[str, Any]] = []
    for ce_chunk in args.chunks:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        tot_toks = 0
        tot_sup = 0
        for ids, labels in sample:
            loss, n_sup = sft.compute_sft_loss(model, ids, labels, ce_chunk=ce_chunk)
            loss.backward()
            model.zero_grad(set_to_none=True)
            tot_toks += len(ids)
            tot_sup += n_sup
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        chunk_results.append({
            "ce_chunk": ce_chunk,
            "records": len(sample),
            "total_tokens": tot_toks,
            "supervised_tokens": tot_sup,
            "elapsed_s": round(dt, 2),
            "tok_per_s": round(tot_toks / max(dt, 1e-6), 1),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        })
        print(f"[profile] {json.dumps(chunk_results[-1])}", flush=True)

    report = {
        "gpu": torch.cuda.get_device_properties(0).name,
        "vram_gb": round(vram_gb, 2),
        "precision": "nf4" if use_nf4 else "bf16",
        "load_s": load_s,
        "tokenize_sample_ms": tok_ms,
        "chunk_sweep": chunk_results,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[profile] wrote {args.out_json}", flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
