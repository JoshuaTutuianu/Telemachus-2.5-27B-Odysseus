#!/usr/bin/env python3
"""Colab GPU Held-Out Benchmark Harness for Telemachus Adapters.

Evaluates Stock (scale=0.0), c5, and any RL/SFT candidates in a SINGLE GPU session
(base model loaded once) on:
1. Held-out `telemachus-sft-test.jsonl` decision points (48 unseen tasks, greedy decoding):
   tool-name exact match, JSON schema validity, exact sub-action, argument F1,
   single-call discipline, no-tool discipline, zero think leaks, mean verifiable reward.
2. Held-out `telemachus-sft-test.jsonl` assistant-only NLL (`test_loss`).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import sys
import time
import types
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

_EVAL_DIR = Path(__file__).resolve().parent
_SCRIPTS_DIR = _EVAL_DIR.parent
for _d in (str(_SCRIPTS_DIR / "rl"), str(_SCRIPTS_DIR / "p2")):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import tool_verifier as tv  # noqa: E402
import train_telemachus_sft as sft  # noqa: E402


def set_lora_scale(model: PeftModel, base_scalings: dict[str, float], scale: float) -> None:
    for name, mod in model.named_modules():
        if name in base_scalings and hasattr(mod, "scaling"):
            for k in list(mod.scaling.keys()):
                mod.scaling[k] = base_scalings[name] * scale


def render_prompt_ids(tokenizer, tools: list[dict[str, Any]], messages: list[dict[str, Any]], enable_thinking: bool) -> list[int]:
    norm_msgs = sft.normalize_messages_for_template(messages)
    kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if tools:
        kwargs["tools"] = tools
    try:
        rendered = tokenizer.apply_chat_template(norm_msgs, enable_thinking=enable_thinking, **kwargs)
    except TypeError:
        rendered = tokenizer.apply_chat_template(norm_msgs, **kwargs)
    return tokenizer(rendered, add_special_tokens=False)["input_ids"]


@torch.no_grad()
def evaluate_arm(
    model,
    tokenizer,
    test_points: list[dict[str, Any]],
    test_episodes: list[dict[str, Any]],
    max_seq_len: int,
    max_new_tokens: int,
    enable_thinking: bool,
    details_out: Path | None = None,
) -> dict[str, Any]:
    model.eval()
    causal = model.get_base_model() if hasattr(model, "peft_config") else model

    # 1. Held-out test NLL
    causal.config.use_cache = False
    tot_nll = 0.0
    tot_tok = 0
    for ep in test_episodes:
        ids, labels = sft.encode_assistant_only(tokenizer, ep.get("tools") or [], ep["messages"], max_seq_len)
        if sum(1 for x in labels if x != -100) < 4:
            continue
        nll, n = sft.compute_sft_loss(model, ids, labels, ce_chunk=512)
        tot_nll += float(nll.item()) * n
        tot_tok += n
    test_loss = round(tot_nll / max(1, tot_tok), 5)

    # 2. Greedy held-out decision-point generation & deterministic verification
    causal.config.use_cache = True
    records: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    for pt_idx, pt in enumerate(test_points, 1):
        p_ids = render_prompt_ids(tokenizer, pt.get("tools") or [], pt["messages"], enable_thinking)
        if len(p_ids) > max_seq_len - max_new_tokens:
            continue
        in_t = torch.tensor([p_ids], dtype=torch.long, device="cuda")
        out_t = model.generate(
            input_ids=in_t,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            use_cache=True,
        )
        comp_ids = out_t[0, len(p_ids) :].tolist()
        comp_txt = tokenizer.decode(comp_ids, skip_special_tokens=False)
        sc = tv.score_completion(comp_txt, pt.get("tools") or [], pt["ground_truth"])
        records.append({
            "point_id": pt["point_id"],
            "family": pt["family"],
            "is_no_tool": sc["is_no_tool"],
            "completion_preview": comp_txt[:300],
            **sc,
        })
        if len(records) % 10 == 0 or pt_idx == len(test_points):
            print(
                f"  [eval] {len(records)}/{len(test_points)} pts ({time.perf_counter()-t0:.1f}s) "
                f"pass={sum(1 for r in records if r['passed'])}/{len(records)}",
                flush=True,
            )

    if details_out is not None:
        details_out.parent.mkdir(parents=True, exist_ok=True)
        details_out.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
            encoding="utf-8",
        )

    elapsed = round(time.perf_counter() - t0, 1)
    tool_recs = [r for r in records if not r["is_no_tool"]]
    notool_recs = [r for r in records if r["is_no_tool"]]

    def rate(arr: list[dict[str, Any]], key: str) -> float:
        return round(sum(1 for x in arr if x[key]) / max(1, len(arr)), 4)

    return {
        "test_loss": test_loss,
        "test_loss_tokens": tot_tok,
        "points_evaluated": len(records),
        "tool_points": len(tool_recs),
        "notool_points": len(notool_recs),
        "overall_pass_rate": rate(records, "passed"),
        "overall_mean_reward": round(statistics.mean(r["reward"] for r in records), 4) if records else 0.0,
        "tool_pass_rate": rate(tool_recs, "passed"),
        "tool_name_acc": rate(tool_recs, "tool_name_ok"),
        "tool_schema_acc": rate(tool_recs, "schema_ok"),
        "tool_action_acc": rate(tool_recs, "action_ok"),
        "tool_arg_f1": round(statistics.mean(r["arg_f1"] for r in tool_recs), 4) if tool_recs else 0.0,
        "tool_single_call_acc": rate(tool_recs, "single_call_ok"),
        "notool_pass_rate": rate(notool_recs, "passed"),
        "think_leaks": sum(1 for r in records if r["had_leak"]),
        "eval_seconds": elapsed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--test-episodes", type=Path, required=True)
    parser.add_argument("--test-points", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", required=True, help="name|peft_dir_or_NONE|scale")
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--max-seq-len", type=int, default=5632)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--max-points", type=int, default=0, help="Optional cap for fast smoke evals")
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--precision", choices=["auto", "bf16", "nf4"], default="auto")
    args = parser.parse_args()

    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    use_nf4 = (args.precision == "nf4") or (args.precision == "auto" and vram_gb < 70.0)
    print(f"[eval-colab] GPU={torch.cuda.get_device_properties(0).name} ({vram_gb:.1f} GB) precision={'nf4' if use_nf4 else 'bf16'}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    test_episodes = [json.loads(l) for l in args.test_episodes.read_text(encoding="utf-8").splitlines() if l.strip()]
    test_points = [json.loads(l) for l in args.test_points.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.max_points > 0:
        test_points = test_points[: args.max_points]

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
    print(f"[eval-colab] model loaded, alloc={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    results: dict[str, Any] = {}
    if args.out_json.exists():
        try:
            results = json.loads(args.out_json.read_text(encoding="utf-8"))
        except Exception:
            results = {}

    for spec in args.arms:
        name, peft_path, scale_str = spec.split("|", 2)
        scale = float(scale_str)
        print(f"\n[eval-colab] === ARM: {name} (adapter={peft_path}, scale={scale}) ===", flush=True)
        details_path = args.out_json.parent / f"{args.out_json.stem}_{name}_details.jsonl"
        if peft_path.upper() == "NONE" or scale == 0.0:
            res = evaluate_arm(base, tokenizer, test_points, test_episodes, args.max_seq_len, args.max_new_tokens, args.enable_thinking, details_out=details_path)
        else:
            model = PeftModel.from_pretrained(base, peft_path, is_trainable=False)
            base_scalings: dict[str, float] = {}
            for mname, mod in model.named_modules():
                if hasattr(mod, "scaling") and isinstance(mod.scaling, dict) and mod.scaling:
                    base_scalings[mname] = float(next(iter(mod.scaling.values())))
            set_lora_scale(model, base_scalings, scale)
            res = evaluate_arm(model, tokenizer, test_points, test_episodes, args.max_seq_len, args.max_new_tokens, args.enable_thinking, details_out=details_path)
            base = model.unload()
            del model
            gc.collect()
            torch.cuda.empty_cache()

        results[name] = {"adapter": peft_path, "scale": scale, **res}
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(f"[eval-colab] {name}: {json.dumps(res)}", flush=True)

    print(f"\n[eval-colab] Wrote {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
