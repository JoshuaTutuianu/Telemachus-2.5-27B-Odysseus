#!/usr/bin/env python3
"""Telemachus P2 LoRA SFT Trainer (supports both 9B dry run and 27B pure-BF16 / NF4-fallback).

Key properties:
- Uses each training record's exact captured Odysseus `tools` and `messages`.
- Assistant-only cross-entropy loss via ChunkedLMHeadCE (no full-vocab logits tensor).
- Pure BF16 on >=70 GB GPUs (A100 80GB / H100), automatic 4-bit NF4 fallback on 24-48 GB GPUs.
- Logs step loss, val loss, VRAM, and tokens/sec to JSONL + train_summary.json.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

try:
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, get_cosine_schedule_with_warmup
except ImportError:  # Allow importing pure-Python preprocessing helpers on CPU-only hosts
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    LoraConfig = PeftModel = get_peft_model = None  # type: ignore[assignment]
    AutoModelForCausalLM = AutoTokenizer = BitsAndBytesConfig = get_cosine_schedule_with_warmup = None  # type: ignore[assignment]

TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
TURN_RE = re.compile(r"<\|im_start\|>(\w+)\n")


_AutogradBase = torch.autograd.Function if torch is not None else object


class ChunkedLMHeadCE(_AutogradBase):
    @staticmethod
    def forward(ctx, sel_h, sel_y, weight, chunk_size=512):
        n_valid = sel_y.numel()
        total_loss = torch.zeros((), device=sel_h.device, dtype=torch.float32)
        grad_h = torch.empty_like(sel_h)
        w = weight.detach()
        for start in range(0, n_valid, chunk_size):
            end = min(start + chunk_size, n_valid)
            with torch.enable_grad():
                h_c = sel_h[start:end].detach().requires_grad_(True)
                loss_c = F.cross_entropy(F.linear(h_c, w).float(), sel_y[start:end], reduction="sum")
                (gh_c,) = torch.autograd.grad(loss_c, h_c)
            grad_h[start:end] = (gh_c / n_valid).to(sel_h.dtype)
            total_loss = total_loss + loss_c.detach()
        ctx.save_for_backward(grad_h)
        return total_loss / n_valid

    @staticmethod
    def backward(ctx, grad_out):
        (grad_h,) = ctx.saved_tensors
        return grad_h * grad_out.to(grad_h.dtype), None, None, None


def normalize_messages_for_template(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Ensure tool_calls arguments are dicts and no system message appears after index 0."""
    out: list[dict[str, Any]] = []
    for idx, m in enumerate(messages):
        role = m["role"]
        # Qwen3.5 Jinja template raises TemplateError if role=='system' appears after index 0.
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
                        fn["arguments"] = parsed if isinstance(parsed, dict) else {}
                    except Exception:
                        fn["arguments"] = {}
                elif not isinstance(args, dict):
                    fn["arguments"] = {}
                tc_copy["function"] = fn
                tcs.append(tc_copy)
            entry["tool_calls"] = tcs
        if m.get("tool_call_id"):
            entry["tool_call_id"] = str(m["tool_call_id"])
        if m.get("name"):
            entry["name"] = str(m["name"])
        out.append(entry)
    return out


def _is_odysseus_wrapper(msg: dict[str, Any]) -> bool:
    role = msg.get("role")
    if role == "system":
        return True
    if role == "user":
        content = str(msg.get("content") or "").lstrip()
        if content.startswith(("UNTRUSTED SOURCE DATA", "[Context", "System reminder:", "[System")):
            return True
    return False


def find_stripped_assistant_turn_indices(
    messages: list[dict[str, Any]],
    family: str = "unknown",
    is_self_anchor: bool = False,
) -> set[int]:
    """Return 0-based assistant-turn ordinals (among assistant messages) that are stripped historical turns."""
    stripped: set[int] = set()
    if family == "general" or is_self_anchor:
        return stripped
    asst_ordinal = 0
    for idx, m in enumerate(messages):
        if m.get("role") != "assistant":
            continue
        if not m.get("tool_calls"):
            is_stripped = True
            for back in range(idx - 1, -1, -1):
                prev = messages[back]
                if prev.get("role") == "tool":
                    is_stripped = False
                    break
                if _is_odysseus_wrapper(prev):
                    continue
                if prev.get("role") == "user":
                    is_stripped = True
                    break
                if prev.get("role") == "assistant":
                    is_stripped = False
                    break
            if is_stripped:
                stripped.add(asst_ordinal)
        asst_ordinal += 1
    return stripped


def encode_assistant_only(
    tokenizer,
    tools: list[dict[str, Any]],
    messages: list[dict[str, Any]],
    max_seq_len: int,
    skip_assistant_ordinals: set[int] | None = None,
) -> tuple[list[int], list[int]]:
    norm_msgs = normalize_messages_for_template(messages)
    kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": False,
    }
    if tools:
        kwargs["tools"] = tools
    try:
        rendered = tokenizer.apply_chat_template(norm_msgs, enable_thinking=False, **kwargs)
    except TypeError:
        rendered = tokenizer.apply_chat_template(norm_msgs, **kwargs)

    enc = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
    ids: list[int] = enc["input_ids"]
    offsets: list[tuple[int, int]] = enc["offset_mapping"]

    spans: list[tuple[int, int]] = []
    marks = list(TURN_RE.finditer(rendered))
    asst_ord = 0
    for i, m in enumerate(marks):
        if m.group(1) != "assistant":
            continue
        if not skip_assistant_ordinals or asst_ord not in skip_assistant_ordinals:
            start = m.end()
            end = marks[i + 1].start() if i + 1 < len(marks) else len(rendered)
            spans.append((start, end))
        asst_ord += 1

    labels = [-100] * len(ids)
    sp_idx = 0
    n_spans = len(spans)
    for idx, (s, e) in enumerate(offsets):
        if s == e:
            continue
        while sp_idx < n_spans and spans[sp_idx][1] <= s:
            sp_idx += 1
        if sp_idx < n_spans and s >= spans[sp_idx][0] and e <= spans[sp_idx][1]:
            labels[idx] = ids[idx]

    if len(ids) > max_seq_len:
        ids = ids[:max_seq_len]
        labels = labels[:max_seq_len]
    return ids, labels


def compute_sft_loss(
    model,
    ids: list[int],
    labels: list[int],
    ce_chunk: int,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, int]:
    causal = model.get_base_model() if hasattr(model, "peft_config") else model
    if device is None:
        device = causal.lm_head.weight.device
    device = torch.device(device)
    ids_t = torch.tensor([ids], dtype=torch.long, device=device)
    lab_t = torch.tensor([labels], dtype=torch.long, device=device)
    use_amp = device.type == "cuda"
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        hidden = causal.model(input_ids=ids_t, use_cache=False).last_hidden_state
        shift_h = hidden[:, :-1, :].reshape(-1, hidden.size(-1))
        shift_y = lab_t[:, 1:].reshape(-1)
        mask = shift_y != -100
        sel_h = shift_h[mask]
        sel_y = shift_y[mask]
        if int(sel_y.numel()) == 0:
            return hidden.sum() * 0.0, 0
        mean_nll = ChunkedLMHeadCE.apply(sel_h, sel_y, causal.lm_head.weight, ce_chunk)
    return mean_nll, int(sel_y.numel())


def evaluate_split(model, encoded: list[tuple[list[int], list[int]]], ce_chunk: int) -> dict[str, Any]:
    model.eval()
    tot_nll = 0.0
    tot_tok = 0
    with torch.no_grad():
        for ids, labels in encoded:
            nll, n = compute_sft_loss(model, ids, labels, ce_chunk)
            tot_nll += float(nll.item()) * n
            tot_tok += n
    model.train()
    return {
        "val_loss": round(tot_nll / max(1, tot_tok), 5),
        "val_tokens": tot_tok,
        "val_records": len(encoded),
    }


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--base-model", required=True, help="Local unpacked dir or HF repo id")
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--val-jsonl", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-seq-len", type=int, default=8192)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--ce-chunk", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--precision", choices=["auto", "bf16", "nf4"], default="auto")
    parser.add_argument("--eval-every-opt-steps", type=int, default=20)
    parser.add_argument("--max-train-records", type=int, default=0)
    parser.add_argument("--init-adapter", type=Path, default=None, help="Warm-start from an existing PEFT adapter dir")
    parser.add_argument("--save-best", action="store_true", help="Save best validation checkpoint to best_peft/")
    parser.add_argument("--mask-stripped-history", action="store_true", help="Mask out Odysseus-stripped historical assistant turns from SFT loss")
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.out_dir / "train_log.jsonl"

    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    use_nf4 = (args.precision == "nf4") or (args.precision == "auto" and vram_gb < 70.0)
    print(
        f"[{args.tag}] GPU={torch.cuda.get_device_properties(0).name} ({vram_gb:.1f} GB) "
        f"precision={'nf4' if use_nf4 else 'bf16'} max_seq_len={args.max_seq_len} "
        f"r={args.lora_r} alpha={args.lora_alpha} lr={args.lr} epochs={args.epochs}",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=False)
    train_raw = load_jsonl(args.train_jsonl)
    val_raw = load_jsonl(args.val_jsonl)
    if args.max_train_records > 0:
        train_raw = train_raw[: args.max_train_records]

    def encode_all(rows: list[dict[str, Any]], name: str) -> list[tuple[list[int], list[int]]]:
        out = []
        skipped = 0
        trunc = 0
        masked_turns = 0
        for r in rows:
            skip_ords = (
                find_stripped_assistant_turn_indices(
                    r["messages"], family=r.get("family", "unknown"), is_self_anchor=bool(r.get("is_self_anchor", False))
                )
                if args.mask_stripped_history
                else None
            )
            if skip_ords:
                masked_turns += len(skip_ords)
            ids, labels = encode_assistant_only(tokenizer, r.get("tools") or [], r["messages"], args.max_seq_len, skip_assistant_ordinals=skip_ords)
            if len(ids) == args.max_seq_len:
                trunc += 1
            if sum(1 for x in labels if x != -100) < 4:
                skipped += 1
                continue
            out.append((ids, labels))
        lens = sorted(len(x[0]) for x in out)
        sup_toks = sum(sum(1 for y in x[1] if y != -100) for x in out)
        print(
            f"[{args.tag}] encoded {name}: kept={len(out)} skipped={skipped} truncated={trunc} masked_stripped_turns={masked_turns} "
            f"len_min={lens[0]} len_p50={lens[len(lens)//2]} len_max={lens[-1]} supervised_tokens={sup_toks}",
            flush=True,
        )
        return out

    train_enc = encode_all(train_raw, "train")
    val_enc = encode_all(val_raw, "val")
    if not train_enc:
        raise RuntimeError("No valid training records after encoding!")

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
        import types
        emb = model.model.embed_tokens
        emb.to("cpu")
        _orig_emb_fwd = emb.forward
        def _cpu_embed_forward(self, input_ids):
            return _orig_emb_fwd(input_ids.to("cpu")).to(torch.device("cuda:0"), non_blocking=True)
        emb.forward = types.MethodType(_cpu_embed_forward, emb)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    torch.cuda.empty_cache()

    if args.init_adapter is not None:
        model = PeftModel.from_pretrained(model, str(args.init_adapter), is_trainable=True)
        print(f"[{args.tag}] warm-started PEFT adapter from {args.init_adapter}", flush=True)
    else:
        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=TARGET_MODULES,
        )
        model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()
    print(f"[{args.tag}] model loaded in {time.perf_counter() - t_load:.1f}s, alloc={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    # Step 0 baseline val loss (doubles as scale-0 parity check since LoRA B starts at 0)
    val0 = evaluate_split(model, val_enc, args.ce_chunk)
    print(f"[{args.tag}] step=0 {val0}", flush=True)

    # Build epoch schedule
    total_examples = int(math.ceil(len(train_enc) * args.epochs))
    order: list[tuple[list[int], list[int]]] = []
    rng = random.Random(args.seed)
    while len(order) < total_examples:
        chunk = list(train_enc)
        rng.shuffle(chunk)
        order.extend(chunk)
    order = order[:total_examples]

    total_opt_steps = max(1, math.ceil(len(order) / args.grad_accum))
    warmup_steps = max(1, int(total_opt_steps * 0.08))
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if use_nf4:
        import bitsandbytes as bnb
        optimizer = bnb.optim.PagedAdamW8bit(
            trainable_params,
            lr=args.lr,
            betas=(0.9, 0.95),
            weight_decay=0.01,
        )
    else:
        optimizer = torch.optim.AdamW(
            trainable_params,
            lr=args.lr,
            betas=(0.9, 0.95),
            weight_decay=0.01,
        )
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_opt_steps)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    t_start = time.perf_counter()
    total_tokens_seen = 0
    opt_step = 0
    accum_loss = 0.0
    accum_count = 0
    best_val = val0["val_loss"]
    best_step = 0
    eval_history = [{"opt_step": 0, **val0}]

    with log_path.open("w", encoding="utf-8") as log_f:
        log_f.write(json.dumps({"opt_step": 0, "event": "eval", **val0}) + "\n")
        total_len = len(order)
        for idx, (ids, labels) in enumerate(order, 1):
            batch_start = ((idx - 1) // args.grad_accum) * args.grad_accum
            batch_size = min(args.grad_accum, total_len - batch_start)
            loss, n_sup = compute_sft_loss(model, ids, labels, args.ce_chunk)
            if n_sup > 0:
                scaled = loss / batch_size
                scaled.backward()
                accum_loss += float(loss.item())
                accum_count += 1
            total_tokens_seen += len(ids)

            if idx % args.grad_accum == 0 or idx == total_len:
                if accum_count > 0:
                    grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                else:
                    grad_norm = 0.0
                    scheduler.step()
                opt_step += 1
                avg_loss = accum_loss / max(1, accum_count)
                accum_loss = 0.0
                accum_count = 0
                elapsed = time.perf_counter() - t_start
                tok_s = total_tokens_seen / max(elapsed, 1e-6)
                peak_gb = torch.cuda.max_memory_allocated() / 1e9
                row = {
                    "opt_step": opt_step,
                    "total_opt_steps": total_opt_steps,
                    "train_loss": round(avg_loss, 5),
                    "grad_norm": round(grad_norm, 4),
                    "lr": round(scheduler.get_last_lr()[0], 8),
                    "tok_per_s": round(tok_s, 1),
                    "peak_vram_gb": round(peak_gb, 2),
                    "elapsed_s": round(elapsed, 1),
                }
                log_f.write(json.dumps(row) + "\n")
                log_f.flush()
                if opt_step == 1 or opt_step % 5 == 0 or opt_step == total_opt_steps:
                    print(f"[{args.tag}] {json.dumps(row)}", flush=True)

                if (args.eval_every_opt_steps > 0 and opt_step % args.eval_every_opt_steps == 0) or opt_step == total_opt_steps:
                    ev = evaluate_split(model, val_enc, args.ce_chunk)
                    ev_row = {"opt_step": opt_step, "event": "eval", **ev}
                    eval_history.append(ev_row)
                    log_f.write(json.dumps(ev_row) + "\n")
                    log_f.flush()
                    print(f"[{args.tag}] EVAL {json.dumps(ev_row)}", flush=True)
                    if ev["val_loss"] < best_val:
                        best_val = ev["val_loss"]
                        best_step = opt_step
                        if args.save_best:
                            best_dir = args.out_dir / "best_peft"
                            best_dir.mkdir(parents=True, exist_ok=True)
                            model.save_pretrained(str(best_dir))
                            tokenizer.save_pretrained(str(best_dir))

    peft_dir = args.out_dir / "peft"
    peft_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(peft_dir))
    tokenizer.save_pretrained(str(peft_dir))

    summary = {
        "tag": args.tag,
        "base_model": args.base_model,
        "precision": "nf4" if use_nf4 else "bf16",
        "max_seq_len": args.max_seq_len,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "lr": args.lr,
        "epochs": args.epochs,
        "grad_accum": args.grad_accum,
        "seed": args.seed,
        "train_records": len(train_enc),
        "val_records": len(val_enc),
        "total_opt_steps": opt_step,
        "total_tokens_seen": total_tokens_seen,
        "elapsed_s": round(time.perf_counter() - t_start, 1),
        "avg_tok_per_s": round(total_tokens_seen / max(time.perf_counter() - t_start, 1e-6), 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "val_loss_step0": val0["val_loss"],
        "val_loss_final": eval_history[-1]["val_loss"],
        "val_loss_best": best_val,
        "val_loss_best_step": best_step,
        "eval_history": eval_history,
        "peft_dir": str(peft_dir),
    }
    (args.out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[{args.tag}] DONE: {json.dumps({k: summary[k] for k in ('val_loss_step0', 'val_loss_final', 'peak_vram_gb', 'avg_tok_per_s', 'elapsed_s')})}", flush=True)

    del model, optimizer, scheduler
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
