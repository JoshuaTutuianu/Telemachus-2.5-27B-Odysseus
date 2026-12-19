#!/usr/bin/env python3
"""GGUF-vs-NF4 Token-Level Logprob Parity Gate (Stage B Step 2).

Loads the unpacked Ternary Bonsai 2.5 27B base in NF4 (matching P2 SFT training)
plus the c5_v2_r8_ep1_s1337 PEFT adapter, runs teacher-forced forward passes over
exact token IDs captured from laptop llama-server (PTQ1_0 @ scale 0.50), and
measures token-level logprob divergence, KL, and GRPO importance-ratio stability
at adapter scales 0.5, 1.0, and 0.0 (disabled).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import statistics
import time
import types
from pathlib import Path
from typing import Any

try:
    import torch
    import torch.nn.functional as F
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
except ImportError:  # Allow importing pure-Python parity math on CPU-only hosts
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    PeftModel = None  # type: ignore[assignment]
    AutoModelForCausalLM = AutoTokenizer = BitsAndBytesConfig = None  # type: ignore[assignment]


def normalize_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for idx, m in enumerate(messages):
        role = m["role"]
        if role == "system" and idx > 0:
            role = "user"
        entry: dict[str, Any] = {"role": role, "content": str(m.get("content") or "")}
        if m.get("tool_calls"):
            tcs = []
            for tc in m["tool_calls"]:
                tc_copy = dict(tc)
                fn = dict(tc_copy.get("function") or {})
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        parsed = json.loads(args)
                        if isinstance(parsed, dict):
                            fn["arguments"] = parsed
                    except Exception:
                        pass
                tc_copy["function"] = fn
                tcs.append(tc_copy)
            entry["tool_calls"] = tcs
        if m.get("tool_call_id"):
            entry["tool_call_id"] = str(m["tool_call_id"])
        if m.get("name"):
            entry["name"] = str(m["name"])
        out.append(entry)
    return out


def render_prompt_ids(tokenizer, request: dict[str, Any]) -> tuple[list[int], str]:
    norm_msgs = normalize_messages(request.get("messages") or [])
    tools = request.get("tools") or []
    kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": True,
    }
    if tools:
        kwargs["tools"] = tools
    try:
        rendered = tokenizer.apply_chat_template(norm_msgs, enable_thinking=True, **kwargs)
    except TypeError:
        rendered = tokenizer.apply_chat_template(norm_msgs, **kwargs)
    ids = tokenizer(rendered, add_special_tokens=False)["input_ids"]
    return ids, rendered


def set_lora_scale(model: PeftModel, base_scalings: dict[str, float], scale: float) -> None:
    for name, mod in model.named_modules():
        if name in base_scalings and hasattr(mod, "scaling"):
            for k in list(mod.scaling.keys()):
                mod.scaling[k] = base_scalings[name] * scale


def compute_completion_logprobs(
    model,
    prompt_ids: list[int],
    comp_ids: list[int],
    max_seq_len: int,
    chunk_size: int = 256,
    device: torch.device | str | None = None,
) -> tuple[list[float], list[int]]:
    """Compute exact log P(comp_ids[i] | prompt_ids + comp_ids[:i]) via chunked lm_head."""
    if not prompt_ids or not comp_ids:
        return [], []
    total_len = len(prompt_ids) + len(comp_ids)
    if total_len > max_seq_len:
        # Keep prefix intact; truncate right only if needed
        keep_comp = max(0, max_seq_len - len(prompt_ids))
        if keep_comp < 4:
            return [], []
        comp_ids = comp_ids[:keep_comp]

    causal = model.get_base_model() if hasattr(model, "peft_config") else model
    if device is None:
        device = next(causal.parameters()).device
    device = torch.device(device)
    full_ids = prompt_ids + comp_ids
    ids_t = torch.tensor([full_ids], dtype=torch.long, device=device)
    use_amp = device.type == "cuda"
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        hidden = causal.model(input_ids=ids_t, use_cache=False).last_hidden_state
        p_len = len(prompt_ids)
        c_len = len(comp_ids)
        # Position p_len - 1 predicts comp_ids[0], ..., p_len + c_len - 2 predicts comp_ids[c_len - 1]
        sel_h = hidden[0, p_len - 1 : p_len + c_len - 1, :]
        target = torch.tensor(comp_ids, dtype=torch.long, device=device)
        w = causal.lm_head.weight

        logprobs: list[float] = []
        argmax_match: list[int] = []
        for start in range(0, c_len, chunk_size):
            end = min(start + chunk_size, c_len)
            logits = F.linear(sel_h[start:end], w).float()
            lse = torch.logsumexp(logits, dim=-1)
            tgt = target[start:end]
            tgt_logits = logits.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            lp = (tgt_logits - lse).cpu().tolist()
            top1 = logits.argmax(dim=-1)
            eq = (top1 == tgt).to(torch.int32).cpu().tolist()
            logprobs.extend(lp)
            argmax_match.extend(eq)
    return logprobs, argmax_match


def split_think_tokens(
    comp_ids: list[int],
    gguf_lps: list[float],
    nf4_lps: list[float],
    hits: list[int],
    think_end_id: int | None,
) -> tuple[tuple[list[float], list[float], list[int]], tuple[list[float], list[float], list[int]]]:
    """Split completion tokens into thinking vs post-think segments.

    If `think_end_id` is None or does not appear in `comp_ids`, all tokens are placed
    in post-think so non-thinking completions are not misclassified as thinking tokens.
    """
    has_think_end = think_end_id is not None and think_end_id in comp_ids
    think_gguf: list[float] = []
    think_nf4: list[float] = []
    think_hits: list[int] = []
    post_gguf: list[float] = []
    post_nf4: list[float] = []
    post_hits: list[int] = []

    in_think = has_think_end
    for tid, glp, nlp, h in zip(comp_ids, gguf_lps, nf4_lps, hits):
        if in_think:
            think_gguf.append(glp)
            think_nf4.append(nlp)
            think_hits.append(h)
            if tid == think_end_id:
                in_think = False
        else:
            post_gguf.append(glp)
            post_nf4.append(nlp)
            post_hits.append(h)
    return (think_gguf, think_nf4, think_hits), (post_gguf, post_nf4, post_hits)


def summarize_diffs(
    gguf_lps: list[float],
    nf4_lps: list[float],
    top1_hits: list[int],
) -> dict[str, Any]:
    n = len(gguf_lps)
    if n == 0:
        return {"n_tokens": 0}
    diffs = [a - b for a, b in zip(nf4_lps, gguf_lps)]
    abs_diffs = sorted(abs(d) for d in diffs)
    ratios = [math.exp(max(-20.0, min(20.0, d))) for d in diffs]
    # Schulman k3 non-negative KL estimator: E[r - 1 - log r] where r = pi_nf4 / pi_gguf
    k3 = [r - 1.0 - d for r, d in zip(ratios, diffs)]
    # Confident tokens (gguf logprob > -0.1 -> prob > 90%)
    conf_hits = [h for h, g in zip(top1_hits, gguf_lps) if g > -0.1]

    def pct(arr: list[float], p: float) -> float:
        idx = min(len(arr) - 1, max(0, int(round(p * (len(arr) - 1)))))
        return round(arr[idx], 5)

    return {
        "n_tokens": n,
        "mean_abs_diff": round(statistics.mean(abs_diffs), 5),
        "median_abs_diff": pct(abs_diffs, 0.50),
        "p90_abs_diff": pct(abs_diffs, 0.90),
        "p95_abs_diff": pct(abs_diffs, 0.95),
        "p99_abs_diff": pct(abs_diffs, 0.99),
        "max_abs_diff": round(abs_diffs[-1], 5),
        "mean_signed_diff_nf4_minus_gguf": round(statistics.mean(diffs), 5),
        "kl_gguf_to_nf4_raw": round(statistics.mean(-d for d in diffs), 5),
        "kl_schulman_k3": round(statistics.mean(k3), 5),
        "ratio_outside_0.8_1.2": round(sum(1 for r in ratios if r < 0.8 or r > 1.2) / n, 4),
        "ratio_outside_0.5_2.0": round(sum(1 for r in ratios if r < 0.5 or r > 2.0) / n, 4),
        "top1_match_all": round(sum(top1_hits) / n, 4),
        "top1_match_confident_gt90": round(sum(conf_hits) / max(1, len(conf_hits)), 4),
        "n_confident_tokens": len(conf_hits),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--peft-dir", required=True)
    parser.add_argument("--rollouts-jsonl", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--max-rollouts", type=int, default=10)
    parser.add_argument("--max-calls", type=int, default=20)
    parser.add_argument("--max-seq-len", type=int, default=8192)
    parser.add_argument("--precision", choices=["auto", "nf4", "bf16"], default="auto")
    args = parser.parse_args()

    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    use_nf4 = (args.precision == "nf4") or (args.precision == "auto" and vram_gb < 70.0)
    print(f"[parity] GPU={torch.cuda.get_device_properties(0).name} ({vram_gb:.1f} GB) precision={'nf4' if use_nf4 else 'bf16'}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=False)
    think_end_id = tokenizer.convert_tokens_to_ids("</think>")
    print(f"[parity] think_end_id={think_end_id}", flush=True)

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

    t0 = time.perf_counter()
    base = AutoModelForCausalLM.from_pretrained(args.base_model, **load_kwargs)
    base.config.use_cache = False
    if use_nf4:
        emb = base.model.embed_tokens
        emb.to("cpu")
        _orig_emb_fwd = emb.forward
        def _cpu_embed_forward(self, input_ids):
            return _orig_emb_fwd(input_ids.to("cpu")).to(input_ids.device, non_blocking=True)
        emb.forward = types.MethodType(_cpu_embed_forward, emb)

    model = PeftModel.from_pretrained(base, args.peft_dir, is_trainable=False)
    model.eval()
    base_scalings: dict[str, float] = {}
    for name, mod in model.named_modules():
        if hasattr(mod, "scaling") and isinstance(mod.scaling, dict) and mod.scaling:
            base_scalings[name] = float(next(iter(mod.scaling.values())))
    print(f"[parity] loaded base + PEFT ({len(base_scalings)} LoRA modules) in {time.perf_counter()-t0:.1f}s, vram={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    # Load rollout LLM calls
    rollouts = [json.loads(l) for l in args.rollouts_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    selected_calls: list[dict[str, Any]] = []
    for r in rollouts[: args.max_rollouts]:
        for c_idx, c in enumerate(r.get("llm_calls") or []):
            if len(c.get("tokens") or []) >= 8:
                selected_calls.append({
                    "task_id": r["task_id"],
                    "rollout_idx": r["rollout_idx"],
                    "call_idx": c_idx,
                    "call": c,
                })
            if len(selected_calls) >= args.max_calls:
                break
        if len(selected_calls) >= args.max_calls:
            break
    print(f"[parity] evaluating {len(selected_calls)} LLM calls from up to {args.max_rollouts} rollouts", flush=True)

    # Pre-render prompt IDs and inspect alignment on call 0
    prepared: list[dict[str, Any]] = []
    for item in selected_calls:
        c = item["call"]
        prompt_ids, rendered = render_prompt_ids(tokenizer, c["request"])
        toks = c["tokens"]
        comp_ids = [int(t["id"]) for t in toks]
        gguf_lps = [float(t["logprob"]) for t in toks]
        if len(prompt_ids) + len(comp_ids) > args.max_seq_len:
            print(f"[parity] skip call {item['task_id']} r{item['rollout_idx']} c{item['call_idx']}: seq_len={len(prompt_ids)+len(comp_ids)} > {args.max_seq_len}", flush=True)
            continue
        prepared.append({
            **item,
            "prompt_ids": prompt_ids,
            "prompt_tail": rendered[-160:],
            "comp_ids": comp_ids,
            "comp_toks": [t.get("token", "") for t in toks],
            "gguf_lps": gguf_lps,
        })

    if prepared:
        print("[parity] sample prompt_tail:", repr(prepared[0]["prompt_tail"]), flush=True)
        print("[parity] sample first 6 comp tokens:", list(zip(prepared[0]["comp_ids"][:6], prepared[0]["comp_toks"][:6])), flush=True)

    results_by_scale: dict[str, Any] = {}
    sample_alignment: list[dict[str, Any]] = []

    for scale in (0.5, 1.0, 0.0):
        set_lora_scale(model, base_scalings, scale)
        all_gguf, all_nf4, all_hits = [], [], []
        think_gguf, think_nf4, think_hits = [], [], []
        post_gguf, post_nf4, post_hits = [], [], []

        for idx, p in enumerate(prepared):
            nf4_lps, hits = compute_completion_logprobs(model, p["prompt_ids"], p["comp_ids"], args.max_seq_len)
            gguf_lps = p["gguf_lps"][: len(nf4_lps)]
            comp_ids = p["comp_ids"][: len(nf4_lps)]
            all_gguf.extend(gguf_lps)
            all_nf4.extend(nf4_lps)
            all_hits.extend(hits)

            (tg, tn, th), (pg, pn, ph) = split_think_tokens(comp_ids, gguf_lps, nf4_lps, hits, think_end_id)
            think_gguf.extend(tg)
            think_nf4.extend(tn)
            think_hits.extend(th)
            post_gguf.extend(pg)
            post_nf4.extend(pn)
            post_hits.extend(ph)

            if scale == 0.5 and idx == 0:
                for k in range(min(15, len(nf4_lps))):
                    sample_alignment.append({
                        "pos": k,
                        "id": comp_ids[k],
                        "tok": p["comp_toks"][k],
                        "gguf_lp": round(gguf_lps[k], 5),
                        "nf4_lp": round(nf4_lps[k], 5),
                        "diff": round(nf4_lps[k] - gguf_lps[k], 5),
                    })

        results_by_scale[f"scale_{scale}"] = {
            "all_tokens": summarize_diffs(all_gguf, all_nf4, all_hits),
            "think_tokens": summarize_diffs(think_gguf, think_nf4, think_hits),
            "post_think_tokens": summarize_diffs(post_gguf, post_nf4, post_hits),
        }
        print(f"[parity] scale={scale} ALL: {json.dumps(results_by_scale[f'scale_{scale}']['all_tokens'])}", flush=True)
        print(f"[parity] scale={scale} POST_THINK: {json.dumps(results_by_scale[f'scale_{scale}']['post_think_tokens'])}", flush=True)

    report = {
        "gpu": torch.cuda.get_device_properties(0).name,
        "precision": "nf4" if use_nf4 else "bf16",
        "calls_evaluated": len(prepared),
        "scales": results_by_scale,
        "sample_alignment_call0_scale0.5": sample_alignment,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[parity] wrote {args.out_json}", flush=True)

    del model, base
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
