#!/usr/bin/env python3
"""True On-Policy GRPO / Dr.GRPO Trainer on Colab GPU (Zero Logprob Mismatch).

Eliminates the PTQ1_0-vs-NF4 importance-ratio noise discovered in Stage B §7 by
generating G rollouts directly from the live Colab policy, scoring deterministically
via `tool_verifier.score_completion`, and updating LoRA weights with exact on-policy
token logprobs + Schulman k3 KL penalty against the reference policy.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import statistics
import sys
import time
import types
from pathlib import Path
from typing import Any

try:
    import torch
    import torch.nn.functional as F
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
except ImportError:
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    PeftModel = None  # type: ignore[assignment]
    AutoModelForCausalLM = AutoTokenizer = BitsAndBytesConfig = None  # type: ignore[assignment]

_RL_DIR = Path(__file__).resolve().parent
_P2_DIR = _RL_DIR.parent / "p2"
for _d in (str(_RL_DIR), str(_P2_DIR)):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import tool_verifier as tv  # noqa: E402
import train_telemachus_sft as sft  # noqa: E402


def compute_group_advantages(rewards: list[float], mode: str = "dr_grpo", eps: float = 1e-6) -> list[float]:
    """Compute group-relative advantages.

    - `dr_grpo`: unbiased centered reward (r_i - mean(r)), avoids std-division length/difficulty bias.
    - `grpo`: classic standardized (r_i - mean(r)) / (std(r) + eps).
    Returns all zeros if group has zero variance.
    """
    if len(rewards) < 2:
        return [0.0 for _ in rewards]
    mean_r = statistics.mean(rewards)
    centered = [r - mean_r for r in rewards]
    std_r = statistics.pstdev(rewards)
    if std_r < eps:
        return [0.0 for _ in rewards]
    if mode == "dr_grpo":
        return centered
    return [c / (std_r + eps) for c in centered]


def compute_grpo_token_loss(
    pi_lps: torch.Tensor,
    old_lps: torch.Tensor,
    ref_lps: torch.Tensor,
    advantage: float,
    clip_eps: float = 0.2,
    kl_beta: float = 0.04,
    norm_denom: float | None = None,
) -> tuple[torch.Tensor, float, float]:
    """Compute token-level clipped GRPO surrogate loss + Schulman k3 KL penalty.

    All tensors have shape [T] (completion tokens only; prompt tokens strictly excluded).
    When `norm_denom` is set (Dr.GRPO mode), divides summed token loss by the fixed
    `norm_denom` instead of `T` so short and long completions have unbiased gradient weight.
    Returns: (scalar_loss, mean_k3_kl, clip_fraction)
    """
    log_ratio = torch.clamp(pi_lps.float() - old_lps.float(), -10.0, 10.0)
    ratio = torch.exp(log_ratio)
    clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
    adv_t = torch.tensor(advantage, device=pi_lps.device, dtype=torch.float32)
    pg_obj = torch.minimum(ratio * adv_t, clipped * adv_t)

    # Schulman k3 non-negative KL(pi || ref): exp(ref - pi) - (ref - pi) - 1
    ref_diff = torch.clamp(ref_lps.float() - pi_lps.float(), -10.0, 10.0)
    k3_kl = torch.exp(ref_diff) - ref_diff - 1.0

    per_tok = -pg_obj + kl_beta * k3_kl
    loss = (per_tok.sum() / float(norm_denom)) if norm_denom is not None else per_tok.mean()
    clip_frac = float(((ratio < 1.0 - clip_eps) | (ratio > 1.0 + clip_eps)).float().mean().item())
    return loss, float(k3_kl.detach().mean().item()), clip_frac


def compute_token_logprobs_differentiable(
    model,
    full_ids: list[int],
    prompt_len: int,
    chunk_size: int = 128,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Compute differentiable per-token log P(comp[i] | prefix) of shape [c_len]."""
    causal = model.get_base_model() if hasattr(model, "peft_config") else model
    if device is None:
        device = causal.lm_head.weight.device
    device = torch.device(device)
    c_len = len(full_ids) - prompt_len
    ids_t = torch.tensor([full_ids], dtype=torch.long, device=device)
    use_amp = device.type == "cuda"
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        hidden = causal.model(input_ids=ids_t, use_cache=False).last_hidden_state
        sel_h = hidden[0, prompt_len - 1 : prompt_len + c_len - 1, :]
        sel_y = ids_t[0, prompt_len : prompt_len + c_len]
        w = causal.lm_head.weight
        lp_chunks = []
        for start in range(0, c_len, chunk_size):
            end = min(start + chunk_size, c_len)
            logits = F.linear(sel_h[start:end], w).float()
            lse = torch.logsumexp(logits, dim=-1)
            tgt_logits = logits.gather(-1, sel_y[start:end].unsqueeze(-1)).squeeze(-1)
            lp_chunks.append(tgt_logits - lse)
    return torch.cat(lp_chunks, dim=0)


def render_prompt_for_gen(tokenizer, tools: list[dict[str, Any]], messages: list[dict[str, Any]], enable_thinking: bool) -> list[int]:
    norm_msgs = sft.normalize_messages_for_template(messages)
    kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if tools:
        kwargs["tools"] = tools
    try:
        rendered = tokenizer.apply_chat_template(norm_msgs, enable_thinking=enable_thinking, **kwargs)
    except TypeError:
        rendered = tokenizer.apply_chat_template(norm_msgs, **kwargs)
    return tokenizer(rendered, add_special_tokens=False)["input_ids"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--init-adapter", type=Path, required=True)
    parser.add_argument("--prompts-jsonl", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=40)
    parser.add_argument("--max-prompt-len", type=int, default=4096)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--lr", type=float, default=3e-6)
    parser.add_argument("--kl-beta", type=float, default=0.04)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--adv-mode", choices=["dr_grpo", "grpo"], default="dr_grpo")
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--init-scale", type=float, default=0.5, help="Bake deployment scale (0.5) into c5 before GRPO")
    parser.add_argument("--gen-batch-size", type=int, default=2, help="Micro-batch size for rollout generation (cuts L4 VRAM)")
    parser.add_argument("--save-every", type=int, default=10, help="Save intermediate PEFT checkpoint every N steps")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--precision", choices=["auto", "bf16", "nf4"], default="auto")
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.out_dir / "grpo_log.jsonl"

    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    use_nf4 = (args.precision == "nf4") or (args.precision == "auto" and vram_gb < 70.0)
    print(
        f"[{args.tag}] On-Policy GRPO GPU={torch.cuda.get_device_properties(0).name} ({vram_gb:.1f} GB) "
        f"G={args.group_size} steps={args.max_steps} lr={args.lr} kl_beta={args.kl_beta} adv={args.adv_mode}",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    raw_prompts = [json.loads(l) for l in args.prompts_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    # Prioritize tool-calling decision points (75%) + no-tool anchors (25%)
    tool_pts = [p for p in raw_prompts if not p["ground_truth"]["is_no_tool"]]
    notool_pts = [p for p in raw_prompts if p["ground_truth"]["is_no_tool"]]
    rng = random.Random(args.seed)
    rng.shuffle(tool_pts)
    rng.shuffle(notool_pts)
    mixed: list[dict[str, Any]] = []
    t_i = n_i = 0
    while t_i < len(tool_pts) or n_i < len(notool_pts):
        for _ in range(3):
            if t_i < len(tool_pts):
                mixed.append(tool_pts[t_i])
                t_i += 1
        if n_i < len(notool_pts):
            mixed.append(notool_pts[n_i])
            n_i += 1

    prepared = []
    for p in mixed:
        p_ids = render_prompt_for_gen(tokenizer, p.get("tools") or [], p["messages"], args.enable_thinking)
        if 8 <= len(p_ids) <= args.max_prompt_len:
            prepared.append({**p, "prompt_ids": p_ids})
    print(f"[{args.tag}] prepared {len(prepared)} prompts (<= {args.max_prompt_len} toks)", flush=True)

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

    base = AutoModelForCausalLM.from_pretrained(args.base_model, **load_kwargs)
    for param in base.parameters():
        param.requires_grad = False
    emb = base.model.embed_tokens
    _orig_emb_fwd = emb.forward

    def _set_embed_device(target: str) -> None:
        if not use_nf4:
            return
        if target == "cpu":
            emb.to("cpu")
            def _cpu_embed_forward(self, input_ids):
                return _orig_emb_fwd(input_ids.to("cpu")).to(torch.device("cuda:0"), non_blocking=True)
            emb.forward = types.MethodType(_cpu_embed_forward, emb)
        else:
            emb.forward = _orig_emb_fwd
            emb.to("cuda:0")
        torch.cuda.empty_cache()

    base.enable_input_require_grads()

    model = PeftModel.from_pretrained(base, str(args.init_adapter), is_trainable=True)
    # Bake deployment scale (e.g., 0.5) into lora_B and disable lora_dropout for exact on-policy RL
    with torch.no_grad():
        for mod in model.modules():
            if hasattr(mod, "lora_B") and isinstance(mod.lora_B, torch.nn.ModuleDict):
                for lin in mod.lora_B.values():
                    if hasattr(lin, "weight") and args.init_scale != 1.0:
                        lin.weight.mul_(args.init_scale)
            if hasattr(mod, "lora_dropout") and isinstance(mod.lora_dropout, torch.nn.ModuleDict):
                for drop in mod.lora_dropout.values():
                    if hasattr(drop, "p"):
                        drop.p = 0.0

    # Keep a tiny CPU snapshot (~40 MB) of initial c5@init_scale LoRA weights for exact c5 KL anchoring!
    trainable_named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    init_lora_cpu = {n: p.detach().cpu().clone() for n, p in trainable_named}
    trainable_params = [p for _, p in trainable_named]
    if use_nf4:
        import bitsandbytes as bnb
        optimizer = bnb.optim.PagedAdamW8bit(trainable_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    else:
        optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)

    t_start = time.perf_counter()
    updates_applied = 0
    zero_var_skipped = 0
    reward_history: list[float] = []
    pass_history: list[float] = []

    with log_path.open("w", encoding="utf-8") as log_f:
        for step_idx in range(1, args.max_steps + 1):
            pt = prepared[(step_idx - 1) % len(prepared)]
            p_ids = pt["prompt_ids"]
            p_len = len(p_ids)

            # 1. On-policy rollout generation in VRAM-safe micro-batches of gen_batch_size
            t_gen = time.perf_counter()
            _set_embed_device("cuda")
            model.eval()
            base.config.use_cache = True
            base.gradient_checkpointing_disable()
            comp_ids_list: list[list[int]] = []
            rewards: list[float] = []
            passes: list[bool] = []
            remaining = args.group_size
            while remaining > 0:
                bs = min(args.gen_batch_size, remaining)
                in_ids = torch.tensor([p_ids] * bs, dtype=torch.long, device="cuda")
                attn_mask = torch.ones_like(in_ids)
                with torch.no_grad():
                    gen_out = model.generate(
                        input_ids=in_ids,
                        attention_mask=attn_mask,
                        max_new_tokens=args.max_new_tokens,
                        do_sample=True,
                        temperature=args.temperature,
                        top_p=0.95,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                        use_cache=True,
                    )
                for g_i in range(bs):
                    seq = gen_out[g_i, p_len:].tolist()
                    while seq and seq[-1] == tokenizer.pad_token_id and len(seq) > 1:
                        seq.pop()
                    if not seq:
                        seq = [tokenizer.eos_token_id]
                    comp_ids_list.append(seq)
                    txt = tokenizer.decode(seq, skip_special_tokens=False)
                    sc = tv.score_completion(txt, pt.get("tools") or [], pt["ground_truth"])
                    rewards.append(float(sc["reward"]))
                    passes.append(bool(sc["passed"]))
                del in_ids, attn_mask, gen_out
                torch.cuda.empty_cache()
                remaining -= bs
            gen_s = time.perf_counter() - t_gen

            advs = compute_group_advantages(rewards, mode=args.adv_mode)
            mean_r = statistics.mean(rewards)
            std_r = statistics.pstdev(rewards) if len(rewards) > 1 else 0.0
            pass_rate = sum(1 for x in passes if x) / max(1, len(passes))
            reward_history.append(mean_r)
            pass_history.append(pass_rate)

            if all(abs(a) < 1e-8 for a in advs):
                zero_var_skipped += 1
                row = {
                    "step": step_idx,
                    "point_id": pt["point_id"],
                    "family": pt["family"],
                    "skipped_zero_var": True,
                    "mean_reward": round(mean_r, 4),
                    "std_reward": round(std_r, 4),
                    "pass_rate": round(pass_rate, 3),
                    "gen_s": round(gen_s, 2),
                }
                log_f.write(json.dumps(row) + "\n")
                log_f.flush()
                if step_idx % 5 == 0 or step_idx == 1:
                    print(f"[{args.tag}] {json.dumps(row)}", flush=True)
                continue

            # 2. Exact on-policy old_lps & exact c5@init_scale ref_lps (0 extra VRAM via ~10ms CPU LoRA swap)
            base.config.use_cache = False
            old_lps_list: list[torch.Tensor] = []
            ref_lps_list: list[torch.Tensor] = []
            with torch.no_grad():
                for seq in comp_ids_list:
                    old_lps_list.append(compute_token_logprobs_differentiable(model, p_ids + seq, p_len).detach())
                # Temporarily swap in frozen initial c5@init_scale weights for exact c5 KL anchor
                cur_lora_cpu = {n: p.detach().cpu().clone() for n, p in trainable_named}
                for n, p in trainable_named:
                    p.copy_(init_lora_cpu[n].to(p.device, non_blocking=True))
                for seq in comp_ids_list:
                    ref_lps_list.append(compute_token_logprobs_differentiable(model, p_ids + seq, p_len).detach())
                for n, p in trainable_named:
                    p.copy_(cur_lora_cpu[n].to(p.device, non_blocking=True))
                del cur_lora_cpu

            # 3. Gradient update with gradient checkpointing
            t_bwd = time.perf_counter()
            _set_embed_device("cpu")
            base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.train()
            optimizer.zero_grad(set_to_none=True)
            tot_loss = 0.0
            tot_kl = 0.0
            tot_clip = 0.0
            valid_g = 0
            for seq, old_lp, ref_lp, adv in zip(comp_ids_list, old_lps_list, ref_lps_list, advs):
                if abs(adv) < 1e-8:
                    continue
                pi_lp = compute_token_logprobs_differentiable(model, p_ids + seq, p_len)
                denom = float(args.max_new_tokens) if args.adv_mode == "dr_grpo" else None
                g_loss, g_kl, g_clip = compute_grpo_token_loss(
                    pi_lp, old_lp, ref_lp, adv, clip_eps=args.clip_eps, kl_beta=args.kl_beta, norm_denom=denom
                )
                (g_loss / args.group_size).backward()
                tot_loss += float(g_loss.item())
                tot_kl += g_kl
                tot_clip += g_clip
                valid_g += 1

            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0))
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            updates_applied += 1
            bwd_s = time.perf_counter() - t_bwd

            row = {
                "step": step_idx,
                "updates": updates_applied,
                "point_id": pt["point_id"],
                "family": pt["family"],
                "mean_reward": round(mean_r, 4),
                "std_reward": round(std_r, 4),
                "pass_rate": round(pass_rate, 3),
                "loss": round(tot_loss / max(1, valid_g), 5),
                "k3_kl": round(tot_kl / max(1, valid_g), 5),
                "clip_frac": round(tot_clip / max(1, valid_g), 4),
                "grad_norm": round(grad_norm, 4),
                "gen_s": round(gen_s, 2),
                "bwd_s": round(bwd_s, 2),
                "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            }
            log_f.write(json.dumps(row) + "\n")
            log_f.flush()
            print(f"[{args.tag}] {json.dumps(row)}", flush=True)
            del old_lps_list, ref_lps_list
            torch.cuda.empty_cache()
            if args.save_every > 0 and step_idx % args.save_every == 0 and step_idx < args.max_steps:
                ckpt_dir = args.out_dir / f"ckpt_step{step_idx}"
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(str(ckpt_dir))

    peft_dir = args.out_dir / "peft"
    peft_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(peft_dir))
    tokenizer.save_pretrained(str(peft_dir))

    summary = {
        "tag": args.tag,
        "method": f"on_policy_{args.adv_mode}",
        "init_adapter": str(args.init_adapter),
        "precision": "nf4" if use_nf4 else "bf16",
        "group_size": args.group_size,
        "steps_run": args.max_steps,
        "updates_applied": updates_applied,
        "zero_var_skipped": zero_var_skipped,
        "mean_reward_first_half": round(statistics.mean(reward_history[: max(1, len(reward_history) // 2)]), 4),
        "mean_reward_second_half": round(statistics.mean(reward_history[len(reward_history) // 2 :]), 4),
        "pass_rate_first_half": round(statistics.mean(pass_history[: max(1, len(pass_history) // 2)]), 4),
        "pass_rate_second_half": round(statistics.mean(pass_history[len(pass_history) // 2 :]), 4),
        "elapsed_s": round(time.perf_counter() - t_start, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "peft_dir": str(peft_dir),
    }
    (args.out_dir / "grpo_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[{args.tag}] DONE: {json.dumps(summary)}", flush=True)

    del model, base, optimizer
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
