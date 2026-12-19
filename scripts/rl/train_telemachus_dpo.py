#!/usr/bin/env python3
"""Telemachus KL-Anchored DPO / RPO Trainer (warm-startable from c5 PEFT).

Key design choices for frozen ternary base + FP16 LoRA:
- Precomputes exact reference logprobs under the initial c5 adapter BEFORE step 0
  (zero extra VRAM and 2x faster training, while anchoring KL directly to c5).
- Uses ChunkedLMHeadLogprob (no full-vocab logits tensor in VRAM; fits on L4 23GB and A100).
- Supports RPO-style NLL anchor (`--sft-alpha`, default 0.1) so chosen tool-call
  likelihood never drifts downward alongside rejected likelihood.
- Logs step loss, DPO margin, reward accuracy, grad norm, VRAM, and tok/s.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import sys
import time
import types
from pathlib import Path
from typing import Any

try:
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, get_cosine_schedule_with_warmup
except ImportError:
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    LoraConfig = PeftModel = get_peft_model = None  # type: ignore[assignment]
    AutoModelForCausalLM = AutoTokenizer = BitsAndBytesConfig = get_cosine_schedule_with_warmup = None  # type: ignore[assignment]

_P2_DIR = Path(__file__).resolve().parent.parent / "p2"
if str(_P2_DIR) not in sys.path:
    sys.path.insert(0, str(_P2_DIR))
import train_telemachus_sft as sft  # noqa: E402


_AutogradBase = torch.autograd.Function if torch is not None else object


class ChunkedLMHeadLogProbSum(_AutogradBase):
    """Differentiable sum of target token log-probabilities without materializing full [N, V] logits."""

    @staticmethod
    def forward(ctx, sel_h, sel_y, weight, chunk_size=512):
        n_valid = sel_y.numel()
        total_lp = torch.zeros((), device=sel_h.device, dtype=torch.float32)
        grad_h = torch.empty_like(sel_h)
        w = weight.detach()
        for start in range(0, n_valid, chunk_size):
            end = min(start + chunk_size, n_valid)
            with torch.enable_grad():
                h_c = sel_h[start:end].detach().requires_grad_(True)
                logits_c = F.linear(h_c, w).float()
                nll_c = F.cross_entropy(logits_c, sel_y[start:end], reduction="sum")
                lp_c = -nll_c
                (gh_c,) = torch.autograd.grad(lp_c, h_c)
            grad_h[start:end] = gh_c.to(sel_h.dtype)
            total_lp = total_lp + lp_c.detach()
        ctx.save_for_backward(grad_h)
        return total_lp

    @staticmethod
    def backward(ctx, grad_out):
        (grad_h,) = ctx.saved_tensors
        return grad_h * grad_out.to(grad_h.dtype), None, None, None


def compute_dpo_loss_terms(
    pi_chosen_lp: torch.Tensor,
    pi_rejected_lp: torch.Tensor,
    ref_chosen_lp: float,
    ref_rejected_lp: float,
    n_chosen_toks: int,
    beta: float = 0.1,
    sft_alpha: float = 0.1,
) -> tuple[torch.Tensor, float, float, float]:
    """Compute KL-anchored DPO + optional RPO NLL anchor loss.

    Returns: (total_loss, dpo_loss_val, implicit_reward_margin, reward_acc)
    """
    ref_c = torch.tensor(ref_chosen_lp, device=pi_chosen_lp.device, dtype=torch.float32)
    ref_r = torch.tensor(ref_rejected_lp, device=pi_rejected_lp.device, dtype=torch.float32)
    chosen_ratio = pi_chosen_lp.float() - ref_c
    rejected_ratio = pi_rejected_lp.float() - ref_r
    logits = beta * (chosen_ratio - rejected_ratio)
    dpo_loss = -F.logsigmoid(logits)
    nll_chosen = -pi_chosen_lp.float() / max(1, n_chosen_toks)
    total_loss = dpo_loss + sft_alpha * nll_chosen
    margin = float((beta * (chosen_ratio - rejected_ratio)).detach().item())
    acc = 1.0 if margin > 0.0 else 0.0
    return total_loss, float(dpo_loss.detach().item()), margin, acc


def compute_dpo_split_scalars(
    pi_chosen_val: float,
    pi_rejected_val: float,
    ref_chosen_lp: float,
    ref_rejected_lp: float,
    n_chosen_toks: int,
    beta: float = 0.1,
    sft_alpha: float = 0.1,
) -> dict[str, float]:
    """Exact scalar derivatives dL/d(pi_c) and dL/d(pi_r) for memory-halved split backward.

    Allows running chosen backward and rejected backward sequentially (one autograd graph
    in VRAM at a time) while producing exact gradients identical to joint backward.
    """
    margin = beta * ((pi_chosen_val - ref_chosen_lp) - (pi_rejected_val - ref_rejected_lp))
    # Numerically stable sigmoid and -logsigmoid
    if margin >= 0.0:
        sig = 1.0 / (1.0 + math.exp(-margin))
        dpo_loss = math.log1p(math.exp(-margin))
    else:
        e_m = math.exp(margin)
        sig = e_m / (1.0 + e_m)
        dpo_loss = -margin + math.log1p(e_m)
    nll_chosen = -pi_chosen_val / max(1, n_chosen_toks)
    total_loss = dpo_loss + sft_alpha * nll_chosen
    # d(-logsigmoid(z))/dz = -(1 - sigmoid(z))
    d_dpo_d_margin = -(1.0 - sig)
    d_loss_d_pi_c = d_dpo_d_margin * beta - (sft_alpha / max(1, n_chosen_toks))
    d_loss_d_pi_r = -d_dpo_d_margin * beta
    return {
        "loss": total_loss,
        "dpo_loss": dpo_loss,
        "margin": margin,
        "acc": 1.0 if margin > 0.0 else 0.0,
        "d_pi_c": d_loss_d_pi_c,
        "d_pi_r": d_loss_d_pi_r,
    }


def encode_pair_completion(
    tokenizer,
    tools: list[dict[str, Any]],
    prompt_messages: list[dict[str, Any]],
    assistant_msg: dict[str, Any],
    max_seq_len: int,
) -> tuple[list[int], int]:
    """Encode prompt + single assistant completion, returning (full_ids, prompt_len)."""
    norm_prompt = sft.normalize_messages_for_template(prompt_messages)
    norm_full = sft.normalize_messages_for_template(list(prompt_messages) + [assistant_msg])
    kwargs_p: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    kwargs_f: dict[str, Any] = {"tokenize": False, "add_generation_prompt": False}
    if tools:
        kwargs_p["tools"] = tools
        kwargs_f["tools"] = tools
    try:
        p_txt = tokenizer.apply_chat_template(norm_prompt, enable_thinking=False, **kwargs_p)
        f_txt = tokenizer.apply_chat_template(norm_full, enable_thinking=False, **kwargs_f)
    except TypeError:
        p_txt = tokenizer.apply_chat_template(norm_prompt, **kwargs_p)
        f_txt = tokenizer.apply_chat_template(norm_full, **kwargs_f)

    p_ids = tokenizer(p_txt, add_special_tokens=False)["input_ids"]
    f_ids = tokenizer(f_txt, add_special_tokens=False)["input_ids"]
    if len(f_ids) > max_seq_len:
        f_ids = f_ids[:max_seq_len]
    # Exact prefix alignment guard against BPE boundary merges
    lcp = 0
    max_cmp = min(len(p_ids), len(f_ids))
    while lcp < max_cmp and p_ids[lcp] == f_ids[lcp]:
        lcp += 1
    return f_ids, lcp


def prepare_rl_adapter(model, init_scale: float = 0.5) -> int:
    """Bake deployment scale into lora_B and disable lora_dropout for exact deterministic RL."""
    disabled_dropout = 0
    with torch.no_grad():
        for mod in model.modules():
            if hasattr(mod, "lora_B") and isinstance(mod.lora_B, torch.nn.ModuleDict):
                for k, lin in mod.lora_B.items():
                    if hasattr(lin, "weight") and init_scale != 1.0:
                        lin.weight.mul_(init_scale)
            if hasattr(mod, "lora_dropout") and isinstance(mod.lora_dropout, torch.nn.ModuleDict):
                for k, drop in mod.lora_dropout.items():
                    if hasattr(drop, "p") and drop.p > 0.0:
                        drop.p = 0.0
                        disabled_dropout += 1
    return disabled_dropout


def compute_completion_lp_sum(
    model,
    full_ids: list[int],
    prompt_len: int,
    ce_chunk: int = 512,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, int]:
    """Compute differentiable sum of log P(completion | prompt) using ChunkedLMHeadLogProbSum."""
    causal = model.get_base_model() if hasattr(model, "peft_config") else model
    if device is None:
        device = causal.lm_head.weight.device
    device = torch.device(device)
    c_len = len(full_ids) - prompt_len
    if prompt_len < 1 or c_len < 1:
        zero = torch.zeros((), device=device, dtype=torch.float32)
        return zero, 0

    ids_t = torch.tensor([full_ids], dtype=torch.long, device=device)
    use_amp = device.type == "cuda"
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        hidden = causal.model(input_ids=ids_t, use_cache=False).last_hidden_state
        sel_h = hidden[0, prompt_len - 1 : prompt_len + c_len - 1, :]
        sel_y = ids_t[0, prompt_len : prompt_len + c_len]
        lp_sum = ChunkedLMHeadLogProbSum.apply(sel_h, sel_y, causal.lm_head.weight, ce_chunk)
    return lp_sum, c_len


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--init-adapter", type=Path, required=True, help="Initial c5 PEFT adapter dir")
    parser.add_argument("--pairs-jsonl", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-seq-len", type=int, default=5632)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--sft-alpha", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--ce-chunk", type=int, default=512)
    parser.add_argument("--max-pairs", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--precision", choices=["auto", "bf16", "nf4"], default="auto")
    parser.add_argument("--init-scale", type=float, default=0.5, help="Bake deployment scale (0.5) into c5 before RL")
    parser.add_argument("--ref-cache", type=Path, default=None, help="JSON cache path for precomputed reference logprobs")
    parser.add_argument("--save-every-opt-steps", type=int, default=0, help="Save intermediate peft checkpoints every N opt steps")
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.out_dir / "dpo_log.jsonl"

    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    use_nf4 = (args.precision == "nf4") or (args.precision == "auto" and vram_gb < 70.0)
    print(
        f"[{args.tag}] DPO GPU={torch.cuda.get_device_properties(0).name} ({vram_gb:.1f} GB) "
        f"precision={'nf4' if use_nf4 else 'bf16'} beta={args.beta} sft_alpha={args.sft_alpha} lr={args.lr}",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=False)
    raw_pairs = [json.loads(l) for l in args.pairs_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    rng = random.Random(args.seed)
    rng.shuffle(raw_pairs)
    if args.max_pairs > 0:
        raw_pairs = raw_pairs[: args.max_pairs]

    encoded_pairs: list[dict[str, Any]] = []
    skipped = 0
    for p in raw_pairs:
        c_ids, c_plen = encode_pair_completion(tokenizer, p.get("tools") or [], p["prompt_messages"], p["chosen"], args.max_seq_len)
        r_ids, r_plen = encode_pair_completion(tokenizer, p.get("tools") or [], p["prompt_messages"], p["rejected"], args.max_seq_len)
        if len(c_ids) - c_plen < 2 or len(r_ids) - r_plen < 2:
            skipped += 1
            continue
        encoded_pairs.append({
            "pair_id": p["pair_id"],
            "source": p.get("source", ""),
            "c_ids": c_ids,
            "c_plen": c_plen,
            "r_ids": r_ids,
            "r_plen": r_plen,
        })
    print(f"[{args.tag}] encoded DPO pairs: kept={len(encoded_pairs)} skipped={skipped}", flush=True)
    if not encoded_pairs:
        raise RuntimeError("No valid DPO pairs after encoding!")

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
    base = AutoModelForCausalLM.from_pretrained(args.base_model, **load_kwargs)
    base.config.use_cache = False
    for param in base.parameters():
        param.requires_grad = False
    if use_nf4:
        emb = base.model.embed_tokens
        emb.to("cpu")
        _orig_emb_fwd = emb.forward
        def _cpu_embed_forward(self, input_ids):
            return _orig_emb_fwd(input_ids.to("cpu")).to(torch.device("cuda:0"), non_blocking=True)
        emb.forward = types.MethodType(_cpu_embed_forward, emb)
    base.enable_input_require_grads()
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    model = PeftModel.from_pretrained(base, str(args.init_adapter), is_trainable=True)
    n_drop = prepare_rl_adapter(model, init_scale=args.init_scale)
    model.print_trainable_parameters()
    print(f"[{args.tag}] loaded base + {args.init_adapter} (init_scale={args.init_scale}, disabled_dropout={n_drop}) in {time.perf_counter() - t_load:.1f}s", flush=True)

    # Precompute exact reference logprobs under initial scaled c5 adapter (content-hashed cache key!)
    t_ref = time.perf_counter()
    ref_cache_data: dict[str, list[float]] = {}
    if args.ref_cache is not None and args.ref_cache.exists():
        try:
            ref_cache_data = json.loads(args.ref_cache.read_text(encoding="utf-8"))
        except Exception:
            ref_cache_data = {}

    cache_hits = 0
    model.eval()
    with torch.no_grad():
        for ep in encoded_pairs:
            ckey = hashlib.sha256(
                json.dumps([ep["pair_id"], str(args.init_adapter), args.init_scale, ep["c_ids"], ep["r_ids"]]).encode("utf-8")
            ).hexdigest()[:24]
            if ckey in ref_cache_data:
                ep["ref_c_lp"], ep["ref_r_lp"] = float(ref_cache_data[ckey][0]), float(ref_cache_data[ckey][1])
                cache_hits += 1
            else:
                ref_c, _ = compute_completion_lp_sum(model, ep["c_ids"], ep["c_plen"], args.ce_chunk)
                ref_r, _ = compute_completion_lp_sum(model, ep["r_ids"], ep["r_plen"], args.ce_chunk)
                ep["ref_c_lp"] = float(ref_c.item())
                ep["ref_r_lp"] = float(ref_r.item())
                ref_cache_data[ckey] = [ep["ref_c_lp"], ep["ref_r_lp"]]
    if args.ref_cache is not None:
        args.ref_cache.parent.mkdir(parents=True, exist_ok=True)
        args.ref_cache.write_text(json.dumps(ref_cache_data), encoding="utf-8")
    print(
        f"[{args.tag}] reference logprobs ready for {len(encoded_pairs)} pairs "
        f"(cache_hits={cache_hits}) in {time.perf_counter() - t_ref:.1f}s",
        flush=True,
    )

    total_examples = int(math.ceil(len(encoded_pairs) * args.epochs))
    order: list[dict[str, Any]] = []
    while len(order) < total_examples:
        chunk = list(encoded_pairs)
        rng.shuffle(chunk)
        order.extend(chunk)
    order = order[:total_examples]

    total_opt_steps = max(1, math.ceil(len(order) / args.grad_accum))
    warmup_steps = max(1, int(total_opt_steps * 0.10))
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if use_nf4:
        import bitsandbytes as bnb
        optimizer = bnb.optim.PagedAdamW8bit(trainable_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    else:
        optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_opt_steps)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    t_start = time.perf_counter()
    total_tokens = 0
    opt_step = 0
    acc_loss = 0.0
    acc_dpo = 0.0
    acc_margin = 0.0
    acc_hits = 0.0
    acc_n = 0

    with log_path.open("w", encoding="utf-8") as log_f:
        total_len = len(order)
        for idx, ep in enumerate(order, 1):
            batch_start = ((idx - 1) // args.grad_accum) * args.grad_accum
            batch_size = min(args.grad_accum, total_len - batch_start)

            # Memory-halved exact split backward: hold only ONE autograd graph in VRAM at a time!
            with torch.no_grad():
                pi_r_probe, _ = compute_completion_lp_sum(model, ep["r_ids"], ep["r_plen"], args.ce_chunk)
                pi_r_val = float(pi_r_probe.item())

            pi_c, n_c = compute_completion_lp_sum(model, ep["c_ids"], ep["c_plen"], args.ce_chunk)
            pi_c_val = float(pi_c.detach().item())
            sc = compute_dpo_split_scalars(
                pi_c_val, pi_r_val, ep["ref_c_lp"], ep["ref_r_lp"], n_c, beta=args.beta, sft_alpha=args.sft_alpha
            )
            (pi_c * (sc["d_pi_c"] / batch_size)).backward()
            del pi_c

            pi_r, _ = compute_completion_lp_sum(model, ep["r_ids"], ep["r_plen"], args.ce_chunk)
            (pi_r * (sc["d_pi_r"] / batch_size)).backward()
            del pi_r

            acc_loss += sc["loss"]
            acc_dpo += sc["dpo_loss"]
            acc_margin += sc["margin"]
            acc_hits += sc["acc"]
            acc_n += 1
            total_tokens += len(ep["c_ids"]) + len(ep["r_ids"])

            if idx % args.grad_accum == 0 or idx == total_len:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0))
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1
                elapsed = time.perf_counter() - t_start
                row = {
                    "opt_step": opt_step,
                    "total_opt_steps": total_opt_steps,
                    "loss": round(acc_loss / max(1, acc_n), 5),
                    "dpo_loss": round(acc_dpo / max(1, acc_n), 5),
                    "margin": round(acc_margin / max(1, acc_n), 5),
                    "reward_acc": round(acc_hits / max(1, acc_n), 4),
                    "grad_norm": round(grad_norm, 4),
                    "lr": round(scheduler.get_last_lr()[0], 8),
                    "tok_per_s": round(total_tokens / max(elapsed, 1e-6), 1),
                    "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
                    "elapsed_s": round(elapsed, 1),
                }
                acc_loss = acc_dpo = acc_margin = acc_hits = 0.0
                acc_n = 0
                log_f.write(json.dumps(row) + "\n")
                log_f.flush()
                if opt_step == 1 or opt_step % 5 == 0 or opt_step == total_opt_steps:
                    print(f"[{args.tag}] {json.dumps(row)}", flush=True)
                if args.save_every_opt_steps > 0 and opt_step % args.save_every_opt_steps == 0 and opt_step < total_opt_steps:
                    ckpt_dir = args.out_dir / f"ckpt_step{opt_step}"
                    ckpt_dir.mkdir(parents=True, exist_ok=True)
                    model.save_pretrained(str(ckpt_dir))

    peft_dir = args.out_dir / "peft"
    peft_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(peft_dir))
    tokenizer.save_pretrained(str(peft_dir))

    summary = {
        "tag": args.tag,
        "method": "kl_anchored_dpo_rpo",
        "init_adapter": str(args.init_adapter),
        "precision": "nf4" if use_nf4 else "bf16",
        "beta": args.beta,
        "sft_alpha": args.sft_alpha,
        "lr": args.lr,
        "epochs": args.epochs,
        "pairs_trained": len(encoded_pairs),
        "total_opt_steps": opt_step,
        "total_tokens": total_tokens,
        "elapsed_s": round(time.perf_counter() - t_start, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "peft_dir": str(peft_dir),
    }
    (args.out_dir / "dpo_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[{args.tag}] DONE: {json.dumps(summary)}", flush=True)

    del model, base, optimizer, scheduler
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
