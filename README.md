# Telemachus-2.5-27B-Odysseus

An open, reproducible FP16 LoRA adapter for PrismML's frozen ternary [Ternary-Bonsai-2.5-27B-PTQ1_0](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF) model, tuned specifically for the [Odysseus](https://github.com/odysseus-dev/odysseus) agent harness (`v0.20.19`) and sized to run on a single 8 GB consumer GPU.

The shipped candidate (`c5_v2_r8_ep1_s1337`) is a 79.7 MB rank-8 F16 GGUF LoRA applied at inference scale `0.50` (`--lora-scaled telemachus-27b-v2-r8-ep1-s1337-f16.gguf:0.5`). Weights are available on [Hugging Face (`Josh128/Telemachus-2.5-27B-Odysseus`)](https://huggingface.co/Josh128/Telemachus-2.5-27B-Odysseus) and the [v1.0.0 GitHub Release](https://github.com/JoshuaTutuianu/Telemachus-2.5-27B-Odysseus/releases/tag/v1.0.0) in both F16 GGUF and Hugging Face PEFT safetensors formats.

## What It Is and Why It Exists

PrismML's Ternary Bonsai 2.5 27B packs a 27B reasoning model into 5.93 GB (`PTQ1_0`), making it one of the strongest local models that fits on an 8 GB laptop GPU alongside a 65k KV cache. However, when run stock inside a real multi-turn agent harness like Odysseus, it hits three concrete failure modes:

1. **Post-tool `forced_final_answer` timeout loops:** On 8 out of 24 multi-turn CRUD turns (memory, documents, contacts), stock Bonsai 2.5 failed to emit a clean final answer after tool execution and looped until hitting the 150-second turn timeout.
2. **Repetitive tool calls:** In live tool-use flows (`notes_list`, `contacts_list`), it re-invoked the same list tool immediately after approval.
3. **Exact-argument and action-routing drift:** It picked the right tool family 23/24 times on CRUD workflows, but only hit exact required arguments on 13/24 turns (54.2%).

Telemachus fixes these harness-specific failure modes without touching or re-ternarizing the base weights. The frozen `PTQ1_0` ternary base stays untouched on disk, and a lightweight 79.7 MB FP16 LoRA side-car steers tool calling, argument formatting, and turn termination. On an 8 GB RTX 3070 Laptop GPU at `-c 65536` (`q4_0` KV with `kv-mean-center-rot.gguf`), the base plus adapter leaves **1,001 MiB of free VRAM** and decodes at ~38 tok/s.

## Quickstart

Download `telemachus-27b-v2-r8-ep1-s1337-f16.gguf` (79.7 MB) from the [v1.0.0 Release](https://github.com/JoshuaTutuianu/Telemachus-2.5-27B-Odysseus/releases/tag/v1.0.0) and serve it with PrismML's [llama.cpp fork](https://github.com/PrismML-Eng/llama.cpp) on top of `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf`:

```bash
llama-server \
  -m models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf \
  --lora-scaled loras/telemachus-27b-v2-r8-ep1-s1337-f16.gguf:0.5 \
  -ngl 99 -fa on -c 65536 -np 1 -ub 64 \
  -ctk q4_0 -ctv q4_0 --kv-mean-center models/kv-mean-center-rot.gguf \
  --host 0.0.0.0 --port 8080 --alias telemachus \
  --jinja --reasoning-format deepseek --reasoning-effort medium \
  --no-reasoning-preserve --min-p 0
```

Odysseus discovers the endpoint automatically via `/v1/models` and `/props` with no harness code changes required. Do not pass `--reasoning-effort low` with Bonsai 2.5; it is unsupported and silently falls back to `xhigh` (6,000+ thinking tokens).

## Headline Results (Same Hardware, Same Flags, Greedy Eval)

![Telemachus c5 vs Stock Bonsai 2.5 27B Benchmark Comparison](assets/benchmark_comparison.png)

All evaluations ran on the same RTX 3070 Laptop 8 GB against upstream Odysseus `v0.20.19` without modifying the harness source. Full candidate and scale-sweep tables live in [docs/RESULTS.md](docs/RESULTS.md), and the pre-registered evaluation contract lives in [docs/EVAL.md](docs/EVAL.md).

| Metric | Stock Bonsai 2.5 27B (P0) | `c5_v2_r8_ep1_s1337` @ `0.50` | Delta |
|---|---:|---:|---:|
| `eval_ajax_basic_tools` (schema / native) | 10/10 / 10/10 | **10/10 / 10/10** | 0 regression |
| `eval_odysseus_tool_use` response quality | 12/20 | **14/20** | **+2** |
| `eval_odysseus_tool_use` repetitive tool calls | 2 | **0** | **-2 (eliminated)** |
| `eval_odysseus_crud` execution success | 20/24 (83.3%) | **21/23 (91.3%)** | **+8.0 pp** |
| `eval_odysseus_crud` exact arguments | 13/24 (54.2%) | **15/23 (65.2%)** | **+11.0 pp** |
| `eval_odysseus_crud` 150s timeout loops | 8 | **0** | **-8 (eliminated)** |
| Visible `<think>` or control-token leaks | 0 | **0** | 0 |
| Free VRAM on 8 GB RTX 3070 (`-c 65536`) | 1,059 MiB | **1,001 MiB** | -58 MiB |

Note on `eval_odysseus_tool_use.py` ceilings: under default `ODYSSEUS_TOOL_APPROVAL_GATE=1`, the 5 email-safety cases are blocked by the harness approval gate and fixture owner mismatch (0/5 across stock and all adapters), and 6 empty-DB read cases report `execution_ok=0` even when `response_quality_ok=1`. These harness ceilings are documented in full in [docs/RESULTS.md](docs/RESULTS.md).

### Uncensored / Heretic Base Compatibility

Telemachus `c5` is trained on the **stock** PrismML `Ternary-Bonsai-2.5-27B-PTQ1_0` base (not abliterated). Because it is a standalone FP16 LoRA side-car, it can also be loaded directly onto `OS-Software/Ternary-Bonsai-2.5-27B-Uncensored-Heretic-GGUF` at `--lora-scaled ...:0.5` with zero retraining:

- **Preserved (0 loss):** `eval_ajax_basic_tools` **10/10**, `eval_odysseus_tool_use` quality **14/20** with **0** repetitive calls, **0** CRUD 150s timeout loops (`8 -> 0`), and **0** think leaks (862 MiB free VRAM on RTX 3070 8 GB at `-c 65536`).
- **Mild multi-turn trade-off:** CRUD execution moves from `21/23 (91.3%)` to `19/23 (82.6%)` and exact args from `15/23 (65.2%)` to `14/23 (60.9%, still +6.7 pp over stock P0)` due to Heretic's shifted ternary weights. Full breakdown in [docs/RESULTS.md](docs/RESULTS.md).

## Architecture, Data, and Compute Budget

- **Base model:** `prism-ml/Ternary-Bonsai-2.5-27B-GGUF` (`PTQ1_0`), unpacked via inverse Hadamard rotation (`scripts/p2/00_unpack_bonsai25_gguf.py`) into BF16 safetensors and loaded as 4-bit NF4 on a single Colab L4 (23 GB VRAM) with CPU-offloaded embeddings and chunked LM-head cross-entropy.
- **LoRA config (`c5_v2_r8_ep1_s1337`):** `r=8`, `alpha=16`, `dropout=0.05` across all 7 linear projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`), `lr=1e-5`, 1.0 epoch, `max_seq_len=5632`, `grad_accum=4`, `seed=1337`, assistant-only loss masking.
- **Training corpus (self-generated, fixture-only):** 457 verified clean episodes across 14 Odysseus tool families (361 train / 48 val / 48 test split strictly by task ID with zero task or prompt overlap, 23.0% self-anchors, zero PII, zero `<think>` leaks). All trajectories were generated locally on the RTX 3070 against disposable fixtures and filtered by a deterministic verifier (`scripts/p1/cook_t1_rollouts.py`). No proprietary teacher traces were distilled.
- **Total compute spent:** 37.81 Colab Compute Units total on NVIDIA L4 (`2.73 CU/hr`) across one 9B pipeline dry run, five 27B SFT candidates (`c1` through `c5`), and the Stage B RL logprob parity gate (0.83 CU). All rollouts, corpus cooking, and evaluations ran locally at 0 CU.

## Key ML Findings

All negative results are preserved alongside positive gains. Six empirical findings stood out across training, evaluation, and RL feasibility testing:

### 1. Lower SFT validation loss produced a worse agent (ternary over-steering)

![SFT Validation Loss Curves and Ternary Over-Steering Analysis](assets/training_and_oversteering.png)

We trained five 27B candidates spanning `r=8` vs `r=16`, 1 epoch vs 2 epochs, and two random seeds:

| Candidate | Corpus | LoRA | Epochs | Val Loss (Step 0 -> Final) | Ajax Native | CRUD Exact Args | CRUD Timeouts |
|---|---|---|---:|---|---:|---:|---:|
| `c1_r8_ep1` @ `0.65` | v1 (221) | `r=8, a=16` | 1.0 | `0.7755 -> 0.7502` | 10/10 | 15/23 (65.2%) | 0 |
| `c2_r16_ep1` @ `0.50` | v1 (221) | `r=16, a=32` | 1.0 | `0.7755 -> 0.7445` | 10/10 | 15/23 (65.2%) | 0 |
| `c3_v2_r16_ep2` @ `0.50` | v2 (299) | `r=16, a=32` | 2.0 | **`0.7238 -> 0.6634`** | 9/10 (-1) | 13/23 (56.5%) | 0 |
| `c4_v2_r8_ep1` @ `0.50` | v2 (299) | `r=8, a=16` | 1.0 | `0.7238 -> 0.6866` | 9/10 (-1) | 14/23 (60.9%) | 0 |
| **`c5_v2_r8_ep1_s1337` @ `0.50`** | v2 (299) | `r=8, a=16` | 1.0 | `0.7238 -> 0.6871` | **10/10** | **15/23 (65.2%)** | **0** |

`c3_v2_r16_ep2` achieved the lowest validation loss (`0.6634`), yet regressed `ajax` from 10/10 to 9/10 and dropped CRUD exact-arg accuracy back from 15/23 to 13/23. On a frozen `PTQ1_0` ternary base, a light 1-epoch `r=8` adapter scaled to `0.50` at inference consistently outperformed heavier 2-epoch / higher-rank adapters. Selecting by task gates and scale sweeps rather than validation loss was critical.

### 2. Why we stopped before off-policy GRPO (GGUF-vs-NF4 logprob parity gate)

![Stage B RL GGUF vs NF4 Logprob Parity Gate and Rollout Variance](assets/rl_parity_gate.png)

After SFT eliminated timeout loops and repetitive calls, total CRUD tool-call count remained near stock parity (34 calls). Before spending 15 to 30 CU on iterated off-policy GRPO (generating rollouts locally on `llama-server` `PTQ1_0` and running gradients on Colab NF4), we ran a 0.83 CU token-level logprob parity gate (`scripts/rl/check_logprob_parity.py`) across 18 LLM calls (4,406 exact rollout tokens):

| Token Slice (`scale=0.5` NF4 vs `PTQ1_0`) | Tokens | Mean `\|Δlp\|` | p95 `\|Δlp\|` | Max `\|Δlp\|` | Raw KL | Schulman k3 KL | Ratio outside `[0.8, 1.2]` | Top-1 Match |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **All assistant tokens** | 4,406 | 0.0921 | 0.4776 | 19.9915 | 0.0529 | 0.0305 | **11.62%** | 90.65% |
| **Thinking tokens (`<think>`)** | 3,186 | **0.1254** | **0.5924** | **19.9915** | **0.0730** | **0.0417** | **15.85%** | 87.16% |
| **Post-think (tool calls / replies)** | 1,220 | 0.0050 | 0.0007 | 1.2824 | 0.0005 | 0.0013 | 0.57% | 99.75% |

Three conclusions fell straight out of this measurement:
- On the thinking tokens where rollouts actually diverge and decide which tools to call, **15.85% of tokens already fall outside GRPO's standard `[0.8, 1.2]` clip band at step 0** before a single gradient update, and the base KL divergence (`0.042` to `0.073`) exceeds a typical GRPO KL penalty budget.
- Post-think tokens align tightly (`mean |Δlp| = 0.0050`) only because 98.8% of them (1,205/1,220) are already near-deterministic (`p > 0.90`).
- Comparing `scale=0.0` (`mean |Δlp| = 0.0920`), `scale=0.5` (`0.0921`), and `scale=1.0` (`0.0917`) showed that the `PTQ1_0 + q4_0 KV` vs `NF4 + BF16 attention` runtime noise floor swamps the LoRA adapter's own logprob shift by roughly two orders of magnitude.

Because importance-ratio GRPO across mismatched quantization backends (`PTQ1_0` rollout policy vs `NF4` training policy) would optimize over noisy ratios, we stopped at the gate and shipped `c5` instead of burning compute. If future RL work is attempted on this stack, rejection-sampled SFT (ReST-EM, which uses no importance ratios) or matched-precision rollouts should be used instead.

### 3. Within-group rollout variance is uneven across tool families
In the 0 CU local rollout check (`48` rollouts across `12` multi-turn training tasks at `temperature=0.65`, `70,309` exact token logprobs captured), only **5 of 12 groups (41.7%)** showed non-zero reward variance (`skills`: std 3.031, `calendar`: std 0.999 and 0.152, `email`: std 0.631 and 0.546). Every `notes` (3/3) and `memory` (3/3) task was already saturated at 4/4 strict 1-call passes on `c5`, meaning future data or ReST-EM effort should focus narrowly on `calendar`, `email`, and `skills`.

### 4. Scale-0 parity verification catches broken unpack/export pipelines early
Before running any evaluations, we verified that loading an exported F16 GGUF LoRA at `--lora-scaled ...:0.0` produced exact greedy token-for-token parity with stock Bonsai 2.5 (`scripts/p2/parity_check_laptop.py`) and verified all 512 LoRA tensor shapes against the base GGUF (`scripts/p2/export_telemachus_gguf.py`).

### 5. Practical serving and harness quirks worth knowing
- **`--reasoning-effort low` fallback:** Unsupported in Bonsai 2.5 and silently falls back to `xhigh`, blowing past turn timeouts. Pin to `--reasoning-effort medium`.
- **`llama-server` logprobs with tools + streaming:** `llama-server` returns `HTTP 400: logprobs is not supported with tools + stream`. Calling non-streaming with `logprobs: true` and re-emitting OpenAI SSE chunks (`scripts/rl/container_proxy.py`) cleanly captures exact token IDs and pre-temperature raw logprobs.
- **Mid-conversation `system` reminders:** Odysseus injects mid-conversation `system` messages that Qwen3.5 Jinja templates reject (`System message must be at the beginning`). Normalizing mid-conversation `system` messages to unsupervised `user` turns (`scripts/p2/train_telemachus_sft.py`) preserves the initial system prompt cleanly.
- **Detached background loops on SSE timeout:** Closing a client SSE stream does not stop Odysseus's server-side agent loop, which can pile up requests on a single-slot `llama-server` (`-np 1`). Cooking and eval clients must call `POST /api/chat/stop/{session_id}` on timeout and poll `/slots` until idle.

## Training & Evaluation Telemetry Dashboard

To monitor Colab L4 training runs, VRAM usage, and multi-turn laptop CRUD sweeps in real time without burning GPU time on evals, we built a local telemetry dashboard tracking all P1/P2/P3/RL stages.

**P2 Training Monitor (Colab L4 NF4 LoRA loss curves, step pace, VRAM, and run comparison):**

![P2 Training Telemetry Dashboard](assets/dashboard_p2_training.png)

**P3 Multi-Turn CRUD Evaluation Matrix (all 9 evaluated candidate/scale arms across 6 Odysseus workflows):**

![P3 CRUD Evaluation Matrix Dashboard](assets/dashboard_p3_eval.png)

## Repository Layout

```text
.
├── README.md
├── LICENSE                         # Apache-2.0
├── docs/
│   ├── PLAN.md                     # Original architecture & phase plan
│   ├── EVAL.md                     # Pre-registered gates & P0 stock baseline
│   ├── COMPUTE-WORKFLOW.md         # Colab budget, runbook, and RL guardrails
│   └── RESULTS.md                  # Full P2/P3 sweep tables & Stage B RL gate report
├── scripts/
│   ├── p1/                         # Fixture-safe rollout cooker & SFT corpus builder
│   ├── p2/                         # PTQ1_0 unpacker, NF4 LoRA trainer, GGUF exporter & parity check
│   ├── p3/                         # Automated laptop scale-sweep eval harness
│   └── rl/                         # Local rollout/logprob proxy & Colab NF4 parity gate
└── artifacts/
    ├── manifest.json               # Corpus split counts & zero-leak report
    ├── p3_summary.json             # Complete P3 eval sweep JSON
    ├── c5_train_summary.json       # Final c5 training metrics & eval curve
    ├── c5_train_log.jsonl          # Per-step training log for c5
    ├── c5_export.json              # SHA-256 & 512-tensor GGUF verification
    ├── rl_pilot_summary.json       # 48-rollout within-group variance summary
    └── rl_parity_report.json       # Full GGUF-vs-NF4 token logprob parity report
```

## License and Acknowledgments

All scripts, documentation, evaluation artifacts, and the Telemachus LoRA adapter weights are released under the **Apache-2.0** license (matching the Apache-2.0 base model `prism-ml/Ternary-Bonsai-2.5-27B-GGUF`). No Odysseus source code is vendored in this repository; all rollout and evaluation scripts interact with Odysseus strictly over its public HTTP API.

Built on prior work and findings from [PrismML](https://huggingface.co/prism-ml), [Odysseus](https://github.com/odysseus-dev/odysseus), `gragonses/Ternary-Bonsai-2.5-27B-OpenCode-LoRA-v4b7`, and `athatheo/tri-bonsai`.
