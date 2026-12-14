#!/usr/bin/env python3
"""Generate publication-quality ML charts for Telemachus-2.5-27B-Odysseus README."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ASSETS_DIR = Path("/home/josh/hillclimb/release/Telemachus-2.5-27B-Odysseus/assets")
ASSETS_DIR.mkdir(parents=True, exist_ok=True)

# Clean modern GitHub-friendly dark-slate styling (high contrast on both light and dark GitHub themes)
BG = "#0d1117"
PANEL = "#161b22"
BORDER = "#30363d"
TEXT = "#e6edf3"
MUTED = "#8b949e"
BLUE = "#58a6ff"
GREEN = "#3fb950"
AMBER = "#d29922"
RED = "#f85149"
PURPLE = "#bc8cff"
CYAN = "#39c5cf"


def style_ax(ax) -> None:
    ax.set_facecolor(PANEL)
    for spine in ax.spines.values():
        spine.set_color(BORDER)
        spine.set_linewidth(1.0)
    ax.tick_params(colors=TEXT, labelsize=9.5)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    ax.title.set_color(TEXT)
    ax.grid(True, color=BORDER, linestyle="--", linewidth=0.6, alpha=0.55)
    ax.set_axisbelow(True)


def make_benchmark_comparison() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), gridspec_kw={"width_ratios": [1.55, 1.0]})
    fig.patch.set_facecolor(BG)

    # Left: Percentage metrics
    metrics = [
        "Ajax Basic Tools\n(Native, n=10)",
        "Tool-Use Quality\n(Live HTTP, n=20)",
        "CRUD Execution\n(6 Workflows)",
        "CRUD Exact Args\n(6 Workflows)",
    ]
    stock = [100.0, 60.0, 83.3, 54.2]
    c5 = [100.0, 70.0, 91.3, 65.2]
    stock_lbl = ["10/10", "12/20", "20/24", "13/24"]
    c5_lbl = ["10/10", "14/20", "21/23", "15/23"]

    x = np.arange(len(metrics))
    w = 0.36
    style_ax(ax1)
    b1 = ax1.bar(x - w / 2, stock, w, label="Stock Bonsai 2.5 27B (P0)", color="#484f58", edgecolor=BORDER)
    b2 = ax1.bar(x + w / 2, c5, w, label="Telemachus c5 @ 0.50 (shipped)", color=GREEN, edgecolor="#238636")

    for bar, lbl in zip(b1, stock_lbl):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.8, lbl, ha="center", va="bottom", color=MUTED, fontsize=8.8, fontweight="bold")
    for bar, lbl, s_v, c_v in zip(b2, c5_lbl, stock, c5):
        h = bar.get_height()
        delta = c_v - s_v
        tag = f"{lbl}\n(+{delta:.1f}pp)" if delta > 0.1 else f"{lbl}\n(parity)"
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.5, tag, ha="center", va="bottom", color=GREEN if delta > 0.1 else TEXT, fontsize=8.5, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics, fontsize=9)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Pass Rate (%)")
    ax1.set_title("Capability & Accuracy (Greedy Eval on RTX 3070 8 GB)", fontsize=11, fontweight="bold", pad=10)
    ax1.legend(loc="lower right", facecolor=BG, edgecolor=BORDER, labelcolor=TEXT, fontsize=9)

    # Right: Failure elimination (lower is better)
    fail_metrics = [
        "CRUD 150s\nTimeout Loops",
        "Repetitive\nTool Calls",
        "Think / Control\nToken Leaks",
    ]
    f_stock = [8, 2, 0]
    f_c5 = [0, 0, 0]
    x2 = np.arange(len(fail_metrics))
    style_ax(ax2)
    fb1 = ax2.bar(x2 - w / 2, f_stock, w, label="Stock (P0)", color=RED, alpha=0.85)
    fb2 = ax2.bar(x2 + w / 2, f_c5, w, label="Telemachus c5 @ 0.50", color=GREEN)

    for bar, v in zip(fb1, f_stock):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.25, str(v), ha="center", va="bottom", color=RED if v > 0 else MUTED, fontsize=9.5, fontweight="bold")
    for bar, v in zip(fb2, f_c5):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.25, "0", ha="center", va="bottom", color=GREEN, fontsize=9.5, fontweight="bold")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(fail_metrics, fontsize=9)
    ax2.set_ylim(0, 9.8)
    ax2.set_ylabel("Error Count (Lower is Better)")
    ax2.set_title("Harness Failure Elimination", fontsize=11, fontweight="bold", pad=10)
    ax2.legend(loc="upper right", facecolor=BG, edgecolor=BORDER, labelcolor=TEXT, fontsize=9)

    fig.suptitle("Telemachus-2.5-27B-Odysseus (c5_v2_r8_ep1_s1337 @ 0.50) vs Stock Bonsai 2.5 27B", color=TEXT, fontsize=12.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(ASSETS_DIR / "benchmark_comparison.png", dpi=180, facecolor=BG)
    plt.close(fig)


def make_training_and_oversteering() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.9), gridspec_kw={"width_ratios": [1.15, 1.0]})
    fig.patch.set_facecolor(BG)

    runs = [
        ("c1_r8_ep1", "c1: v1, r=8, 1ep (s42)", CYAN, "--"),
        ("c2_r16_ep1", "c2: v1, r=16, 1ep (s1337)", BLUE, "--"),
        ("c3_v2_r16_ep2", "c3: v2, r=16, 2ep (lowest loss)", RED, "-"),
        ("c4_v2_r8_ep1", "c4: v2, r=8, 1ep (s42)", AMBER, "-"),
        ("c5_v2_r8_ep1_s1337", "c5: v2, r=8, 1ep (s1337, SHIPPED)", GREEN, "-"),
    ]

    style_ax(ax1)
    for folder, label, color, ls in runs:
        p = Path(f"/home/josh/hillclimb/runs/p2/{folder}/train_summary.json")
        d = json.loads(p.read_text(encoding="utf-8"))
        hist = d.get("eval_history") or []
        xs = [h["opt_step"] for h in hist]
        ys = [h["val_loss"] for h in hist]
        lw = 2.6 if "c5" in folder or "c3" in folder else 1.8
        ax1.plot(xs, ys, marker="o", markersize=5.5, color=color, linestyle=ls, linewidth=lw, label=label)

    ax1.annotate(
        "c3 lowest val loss (0.6634)\nbut over-steers ternary base",
        xy=(150, 0.6634), xytext=(55, 0.648),
        color=RED, fontsize=8.5, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=RED, lw=1.2),
    )
    ax1.annotate(
        "c5 shipped (0.6871)",
        xy=(75, 0.6871), xytext=(92, 0.708),
        color=GREEN, fontsize=8.8, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.2),
    )
    ax1.set_xlabel("Optimizer Step (grad_accum=4, Colab L4 NF4)")
    ax1.set_ylabel("Assistant-Only Validation Loss")
    ax1.set_title("Validation Loss Curves Across All 5 Candidates", fontsize=11, fontweight="bold", pad=10)
    ax1.set_ylim(0.645, 0.79)
    ax1.legend(loc="upper right", facecolor=BG, edgecolor=BORDER, labelcolor=TEXT, fontsize=8.3)

    # Right: Val loss vs CRUD Exact-Arg Accuracy (the ternary over-steering finding)
    style_ax(ax2)
    pts = [
        ("c1 @ 0.65", 0.7502, 65.2, 10, CYAN),
        ("c2 @ 0.50", 0.7445, 65.2, 10, BLUE),
        ("c3 @ 0.50\n(2ep, r=16)", 0.6634, 56.5, 9, RED),
        ("c4 @ 0.50", 0.6866, 60.9, 9, AMBER),
        ("c5 @ 0.50\n(SHIPPED)", 0.6871, 65.2, 10, GREEN),
    ]
    ax2.axhline(54.2, color=MUTED, linestyle=":", linewidth=1.2, label="Stock P0 CRUD Exact Args (54.2%)")
    for name, vloss, exact, ajax, col in pts:
        marker = "*" if "c5" in name else ("X" if ajax < 10 else "o")
        ms = 210 if "c5" in name else 105
        ax2.scatter([vloss], [exact], s=ms, color=col, marker=marker, zorder=5, edgecolors=BG, linewidths=0.8)
        dx, dy = 0.004, 0.8
        if "c3" in name:
            dx, dy = 0.036, 0.2
        elif "c4" in name:
            dx, dy = 0.006, -1.7
        elif "c5" in name:
            dx, dy = 0.006, 0.7
        elif "c1" in name:
            dx, dy = 0.006, 0.9
        elif "c2" in name:
            dx, dy = -0.004, -2.0
        tag = f"{name}\n(ajax {ajax}/10)"
        ax2.text(vloss + dx, exact + dy, tag, color=col, fontsize=8.4, fontweight="bold")

    ax2.invert_xaxis()  # Lower loss to the right (better loss -> right)
    ax2.set_xlim(0.768, 0.648)
    ax2.set_ylim(51.5, 69.5)
    ax2.set_xlabel("Final Validation Loss (lower -> right)")
    ax2.set_ylabel("CRUD Exact-Arg Accuracy (%)")
    ax2.set_title("Finding #1: Lower Loss != Better Ternary Agent", fontsize=11, fontweight="bold", pad=10)
    ax2.legend(loc="lower left", facecolor=BG, edgecolor=BORDER, labelcolor=TEXT, fontsize=8.5)

    fig.suptitle("SFT Training Progression & Ternary Over-Steering Analysis", color=TEXT, fontsize=12.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(ASSETS_DIR / "training_and_oversteering.png", dpi=180, facecolor=BG)
    plt.close(fig)


def make_rl_parity_gate() -> None:
    parity = json.loads(Path("/home/josh/hillclimb/runs/rl/parity_report.json").read_text(encoding="utf-8"))
    pilot = json.loads(Path("/home/josh/hillclimb/runs/rl/pilot_summary.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.8), gridspec_kw={"width_ratios": [1.05, 1.15]})
    fig.patch.set_facecolor(BG)

    # Left: GGUF vs NF4 divergence (Think vs Post-Think)
    style_ax(ax1)
    s05 = parity["scales"]["scale_0.5"]
    cats = ["Mean |Δlp|", "p95 |Δlp|", "Raw KL\n(gguf→nf4)", "% Outside\n[0.8, 1.2] Clip"]
    think_vals = [
        s05["think_tokens"]["mean_abs_diff"],
        s05["think_tokens"]["p95_abs_diff"],
        s05["think_tokens"]["kl_gguf_to_nf4_raw"],
        s05["think_tokens"]["ratio_outside_0.8_1.2"],
    ]
    post_vals = [
        s05["post_think_tokens"]["mean_abs_diff"],
        s05["post_think_tokens"]["p95_abs_diff"],
        s05["post_think_tokens"]["kl_gguf_to_nf4_raw"],
        s05["post_think_tokens"]["ratio_outside_0.8_1.2"],
    ]
    x = np.arange(len(cats))
    w = 0.36
    b1 = ax1.bar(x - w / 2, think_vals, w, label="Thinking Tokens (n=3,186)", color=RED, alpha=0.88)
    b2 = ax1.bar(x + w / 2, post_vals, w, label="Post-Think Tool/Reply (n=1,220)", color=BLUE, alpha=0.9)

    for i, (bar, v) in enumerate(zip(b1, think_vals)):
        lbl = f"{v*100:.1f}%" if i == 3 else f"{v:.3f}"
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.018, lbl, ha="center", va="bottom", color=RED, fontsize=8.6, fontweight="bold")
    for i, (bar, v) in enumerate(zip(b2, post_vals)):
        lbl = f"{v*100:.2f}%" if i == 3 else f"{v:.4f}"
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.018, lbl, ha="center", va="bottom", color=BLUE, fontsize=8.4, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=9)
    ax1.set_ylim(0, 0.72)
    ax1.set_ylabel("Divergence / Fraction (Step 0, Before Training)")
    ax1.set_title("GGUF PTQ1_0 vs Colab NF4 Logprob Divergence", fontsize=11, fontweight="bold", pad=10)
    ax1.legend(loc="upper right", facecolor=BG, edgecolor=BORDER, labelcolor=TEXT, fontsize=8.8)

    # Right: Within-group rollout reward std across 12 multi-turn training tasks
    style_ax(ax2)
    groups = sorted(pilot["groups"], key=lambda g: g["reward_std"], reverse=True)
    labels = [g["task_id"].replace("tele_", "").replace("_v2_", " ") for g in groups]
    stds = [g["reward_std"] for g in groups]
    colors = [AMBER if s > 0 else "#484f58" for s in stds]
    y = np.arange(len(labels))
    bars = ax2.barh(y, stds, color=colors, edgecolor=BORDER, height=0.68)
    ax2.invert_yaxis()
    for bar, g in zip(bars, groups):
        s = g["reward_std"]
        txt = f"std={s:.2f} (strict {g['strict_pass']})" if s > 0 else f"saturated (strict {g['strict_pass']})"
        ax2.text(s + 0.07, bar.get_y() + bar.get_height() / 2, txt, va="center", ha="left", color=AMBER if s > 0 else MUTED, fontsize=8.2, fontweight="bold" if s > 0 else "normal")

    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontsize=8.5)
    ax2.set_xlim(0, 4.15)
    ax2.set_xlabel("Within-Group Reward Std (4 Rollouts/Task @ temp=0.65)")
    ax2.set_title("Local Rollout Variance: 5/12 Non-Zero, 7/12 Saturated", fontsize=11, fontweight="bold", pad=10)

    fig.suptitle("Stage B RL Feasibility Gate (0.83 CU): Why We Stopped Before Off-Policy GRPO", color=TEXT, fontsize=12.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(ASSETS_DIR / "rl_parity_gate.png", dpi=180, facecolor=BG)
    plt.close(fig)


if __name__ == "__main__":
    make_benchmark_comparison()
    make_training_and_oversteering()
    make_rl_parity_gate()
    print("Generated 3 publication charts in", ASSETS_DIR)
