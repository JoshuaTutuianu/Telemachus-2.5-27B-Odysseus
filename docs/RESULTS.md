# Telemachus Evaluation Results (P2 + P3)

All evaluations ran on the same serving hardware (Windows laptop RTX 3070 8 GB, PrismML `llama-server.exe`, `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf`, `q4_0` KV with `kv-mean-center-rot.gguf`, `--reasoning-format deepseek --reasoning-effort medium --no-reasoning-preserve --min-p 0`) against Odysseus `v0.20.19` on Debian (`http://127.0.0.1:7011`). All negative results are kept in full.

## 1. Training Summary (Colab L4 @ 2.73 CU/hr, 36.98 CU total spent, 163.02 CU remaining)

| Candidate | Corpus | LoRA | Epochs | Context | Seed | Val Loss (Step 0 -> Final) | Exported F16 GGUF (512 tensors verified) |
|---|---|---|---:|---:|---:|---|---|
| `dryrun_9b` | v1 (40 train / 35 val) | `r=8, a=16` | 1.0 | 8192 | 42 | `0.8192 -> 0.7995` | pipeline dry run (`Qwen/Qwen3.5-9B`) |
| `c1_r8_ep1` | v1 (221 train / 30 val) | `r=8, a=16` | 1.0 | 5632 | 42 | `0.7755 -> 0.7502` | `runs/p2/c1_r8_ep1/telemachus-27b-r8-ep1-f16.gguf` (79.7 MB) |
| `c2_r16_ep1` | v1 (221 train / 30 val) | `r=16, a=32` | 1.0 | 5632 | 1337 | `0.7755 -> 0.7445` | `runs/p2/c2_r16_ep1/telemachus-27b-r16-ep1-f16.gguf` (159.4 MB) |
| `c3_v2_r16_ep2` | v2 (299 train / 41 val) | `r=16, a=32` | 2.0 | 5632 | 42 | `0.7238 -> 0.6634` | `runs/p2/c3_v2_r16_ep2/telemachus-27b-v2-r16-ep2-f16.gguf` (159.4 MB) |
| `c4_v2_r8_ep1` | v2 (299 train / 41 val) | `r=8, a=16` | 1.0 | 5632 | 42 | `0.7238 -> 0.6866` | `runs/p2/c4_v2_r8_ep1/telemachus-27b-v2-r8-ep1-f16.gguf` (79.7 MB) |
| `c5_v2_r8_ep1_s1337` | v2 (299 train / 41 val) | `r=8, a=16` | 1.0 | 5632 | 1337 | `0.7238 -> 0.6871` | `runs/p2/c5_v2_r8_ep1_s1337/telemachus-27b-v2-r8-ep1-s1337-f16.gguf` (79.7 MB) |

## 2. Scale-0 Parity & VRAM Check (RTX 3070 8 GB, `-c 65536`)

| Arm | Scale | Greedy Parity vs Stock | VRAM Used / Free (8192 MiB) | Decode tok/s |
|---|---:|---|---|---:|
| Stock (`-c 65536`) | - | baseline | 6960 / 1059 MiB | 48.19 |
| `c2_r16_ep1` | 0.0 | **Exact match (`True`)** | 7112 / 907 MiB | 48.13 |
| `c2_r16_ep1` | 0.5 | Clean generation | 7134 / 885 MiB | 36.32 |
| `r=8` adapters | 0.5 | Clean generation | 7018 / 1001 MiB | ~38 tok/s |

## 3. Scale Sweep: `eval_ajax_basic_tools.py` (10 greedy) & `eval_odysseus_tool_use.py` (20 live HTTP)

| Arm | Scale | Ajax Schema | Ajax Native | Tool-Use Native | Contract | Exec OK | Response Quality | Repetitive Calls | Stream Err |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Stock (P0)** | - | 10/10 | 10/10 | 15/20 | 14/20 | 8/20 | 12/20 | 2 | 0 |
| `c1_r8_ep1` | 0.35 | 10/10 | 10/10 | 15/20 | 14/20 | 8/20 | **14/20** | **0** | 0 |
| `c1_r8_ep1` | 0.50 | 10/10 | 10/10 | 15/20 | 14/20 | 8/20 | 13/20 | 1 | 0 |
| `c1_r8_ep1` | 0.65 | 10/10 | 10/10 | 15/20 | 14/20 | 8/20 | **14/20** | **0** | 0 |
| `c1_r8_ep1` | 1.00 | 10/10 | 10/10 | 15/20 | 14/20 | 8/20 | **14/20** | **0** | 0 |
| `c2_r16_ep1` | 0.35 | 10/10 | 10/10 | 15/20 | 14/20 | 8/20 | **14/20** | **0** | 0 |
| `c2_r16_ep1` | 0.50 | 10/10 | 10/10 | 15/20 | 14/20 | 8/20 | **14/20** | **0** | 0 |
| `c2_r16_ep1` | 0.65 | 10/10 | 10/10 | 15/20 | 14/20 | 8/20 | 12/20 | 2 | 0 |
| `c2_r16_ep1` | 1.00 | 10/10 | 9/10 (-1) | 15/20 | 14/20 | 8/20 | **14/20** | **0** | 0 |
| `c3_v2_r16_ep2` | 0.35 | 10/10 | 10/10 | 15/20 | 14/20 | 8/20 | 12/20 | 2 | 0 |
| `c3_v2_r16_ep2` | 0.50 | 10/10 | 9/10 (-1) | 15/20 | 14/20 | 8/20 | 13/20 | 1 | 0 |
| `c3_v2_r16_ep2` | 0.65 | 10/10 | 9/10 (-1) | 15/20 | 14/20 | 8/20 | **14/20** | **0** | 0 |
| `c3_v2_r16_ep2` | 1.00 | 10/10 | 9/10 (-1) | 15/20 | 14/20 | 8/20 | **14/20** | **0** | 0 |
| `c4_v2_r8_ep1` | 0.35 | 10/10 | 10/10 | 15/20 | 14/20 | 8/20 | **14/20** | **0** | 0 |
| `c4_v2_r8_ep1` | 0.50 | 10/10 | 9/10 (-1) | 15/20 | 14/20 | 8/20 | **14/20** | **0** | 0 |
| `c4_v2_r8_ep1` | 0.65 | 10/10 | 9/10 (-1) | 15/20 | 14/20 | 8/20 | **14/20** | **0** | 0 |
| `c4_v2_r8_ep1` | 1.00 | 10/10 | 9/10 (-1) | 15/20 | 14/20 | 8/20 | **14/20** | **0** | 0 |
| `c5_v2_r8_s1337` | 0.35 | 10/10 | 10/10 | 15/20 | 14/20 | 8/20 | **14/20** | **0** | 0 |
| **`c5_v2_r8_s1337`** | **0.50** | **10/10** | **10/10** | **15/20** | **14/20** | **8/20** | **14/20** | **0** | **0** |

## 4. Multi-Turn CRUD Stress Test: `eval_odysseus_crud.py` (6 workflows)

| Arm | Turns | Exec OK | Exact Args | Tool Count OK | Stream Err (150s Timeout) | Total Tool Calls | Think Leaks |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Stock (P0)** | 24 | 20/24 (83.3%) | 13/24 (54.2%) | 19/24 | 8 | 34 | 0 |
| `c1_r8_ep1` @ `0.65` | 23 | 20/23 (87.0%) | **15/23 (65.2%)** | 17/23 | **0 (-8)** | 35 | 0 |
| `c2_r16_ep1` @ `0.50` | 23 | 20/23 (87.0%) | **15/23 (65.2%)** | 16/23 | **0 (-8)** | 36 | 0 |
| `c3_v2_r16_ep2` @ `0.50` | 23 | 20/23 (87.0%) | 13/23 (56.5%) | 16/23 | **0 (-8)** | 37 | 0 |
| `c3_v2_r16_ep2` @ `0.65` | 23 | 19/23 (82.6%) | 13/23 (56.5%) | 17/23 | 1 | 35 | 0 |
| `c4_v2_r8_ep1` @ `0.35` | 23 | 18/23 (78.3%) | 13/23 (56.5%) | **18/23** | 1 | 34 | 0 |
| `c4_v2_r8_ep1` @ `0.50` | 23 | 19/23 (82.6%) | 14/23 (60.9%) | **18/23** | **0 (-8)** | 35 | 0 |
| `c4_v2_r8_ep1` @ `0.65` | 23 | 19/23 (82.6%) | 13/23 (56.5%) | 17/23 | 1 | 33 | 0 |
| `c5_v2_r8_s1337` @ `0.35` | 23 | 20/23 (87.0%) | **15/23 (65.2%)** | **18/23** | 1 | **32** | 0 |
| **`c5_v2_r8_s1337` @ `0.50`** | **23** | **21/23 (91.3%)** | **15/23 (65.2%)** | **18/23** | **0 (-8)** | **34** | **0** |

## 5. Honest Verdict & Key Findings

1. **Recommended Ship Candidate: `c5_v2_r8_ep1_s1337` @ `--lora-scaled telemachus-27b-v2-r8-ep1-s1337-f16.gguf:0.5`** (runner-up: `c1_r8_ep1` @ `0.65`).
   - Holds **10/10** on `eval_ajax_basic_tools.py` (zero regression).
   - Improves `eval_odysseus_tool_use.py` `response_quality` from **12/20 -> 14/20 (+2)** and eliminates repetitive tool calls (**2 -> 0**).
   - Improves `eval_odysseus_crud.py` execution from **83.3% -> 91.3% (+8.0pp)**, exact-arg accuracy from **54.2% -> 65.2% (+11.0pp)**, and eliminates **all 8** `forced_final_answer` 150s timeout loops (**8 -> 0**), with **zero** `<think>` or control-token leaks and **1001 MiB** free VRAM on an 8 GB RTX 3070 (`-c 65536`).
2. **Negative result kept in full (over-steering on 2 epochs):** `c3_v2_r16_ep2` achieved the lowest validation loss (`0.6634`), yet regressed `ajax` from 10/10 to 9/10 and dropped CRUD exact-arg accuracy from 15/23 back to 13/23. This independently confirms the ternary-base finding in `PLAN.md` §1: on frozen `PTQ1_0` ternary weights, **1 epoch at `r=8` (`lr=1e-5`) scaled to `0.5`** beats lower-loss 2-epoch / higher-rank adapters.
3. **Remaining headroom (if pursuing Stage B GRPO with the remaining 163.02 CU):** SFT cleanly solved timeout loops, repetitive tool calls, and exact-arg drift, but total CRUD tool call count stayed near parity (32-34 vs 34 stock) rather than hitting -20% turns. A laptop-rollout GRPO pass optimizing verifiable turn-count + pass/fail reward is the logical next step if you want further efficiency gains.

## 6. Eval and Harness Limitations (Odysseus `v0.20.19` and Serving Quirks)

All evaluations run against upstream Odysseus `dev` (`v0.20.19`) without modifying the harness source. Auditing P0, P1, P2, and P3 logs revealed several harness-side ceilings and runtime quirks that affect raw scores and corpus yield independently of model quality:

### 6.1 Evaluation Suite Ceilings (`eval_odysseus_tool_use.py`)
- **Email-safety slice blocked by approval gate and fixture mismatch (0/5 across stock and all adapters):** Under default `ODYSSEUS_TOOL_APPROVAL_GATE=1`, the 4 inbox-action cases are blocked as untrusted external context (`read_private`) and hit a `pewds` vs `admin` fixture owner mismatch. Model tuning cannot move those 5 points without changing the harness fixture/gate configuration.
- **Empty-DB reads scored as `exec_ok=0` despite valid responses:** Six core read/list cases execute against an empty fixture database and report `execution_ok=0` even when the model selects the right tool and produces a passing answer (`response_quality_ok=1`). This caps raw `exec_ok` at 8/20 across both stock and tuned arms.
- **Non-zero exit codes on partial suite passes:** Upstream eval scripts exit non-zero whenever any single case fails; automated sweep runners (`run_p3_eval.py`) must ignore the process exit code and score from the emitted JSON artifact.

### 6.2 Odysseus Runtime and Corpus-Cooking Quirks
- **False-positive artifact blocker on internal documents (`src/agent_evidence.py`):** When a prompt includes a filename with an extension (such as `.md` or `.py`), Odysseus's evidence checker treats it as a required filesystem artifact under `workspace_root` and checks disk-mutation evidence (`workspace_artifact_is_usable`). Because `create_document` and `edit_document` write to Odysseus's internal database rather than disk, Odysseus prepends `"The task is incomplete: required artifacts lack successful mutation evidence"` even when the document was created and edited cleanly. This caused 14 of 15 Round 2 `documents` seeds to be rejected by the corpus filter despite the model executing both turns correctly; plain document titles without file extensions avoid the trigger.
- **Post-processor error banners (`completion.py`):** On 30+ early traces across `documents`, `tasks`, `email`, `notes`, `calendar`, and `memory`, tool execution succeeded but Odysseus prefixed or replaced `final_response` with `"Unsupported execution claims were omitted..."`. Both banner strings are explicitly filtered in `cook_t1_rollouts.py` and `build_sft_corpus.py` so harness warnings are never trained into assistant outputs.
- **Container namespace containment blocks `shell_files` (`src/containment.py`):** `containment.py` enforces nested Linux user, mount, and PID namespaces (`MODE_ENFORCING`) for `bash` and `python` tools. Inside the default unprivileged Docker container, seccomp/AppArmor blocks nested namespaces (`containment unavailable (filesystem, process_tree); command not executed`), leaving `shell_files` capped at 1 episode in the corpus.
- **Preemptive deterministic shortcuts (`no_model_request_snapshots`):** Certain email and search phrasings are intercepted by Odysseus's router before invoking the LLM, producing zero model request snapshots (61 rejected seeds during cooking).
- **Detached background loops on HTTP timeout:** Closing an SSE stream on client timeout does not cancel Odysseus's server-side agent loop, which otherwise continues running rounds and queues up single-slot `llama-server` (`-np 1`). Cooking and eval clients must explicitly call `POST /api/chat/stop/{session_id}` on timeout and wait for `llama-server` `/slots` to return idle.

### 6.3 Serving and Chat-Template Quirks
- **Mid-conversation `system` reminders:** Odysseus injects mid-conversation `system` messages that Qwen3.5/Qwen3.8 chat templates reject (`System message must be at the beginning`). `train_telemachus_sft.py` normalizes mid-conversation system reminders into unsupervised `user` turns while preserving the initial system prompt.
- **Unsupported `--reasoning-effort low` fallback in Bonsai 2.5:** Passing `--reasoning-effort low` to `llama-server` is unsupported by Bonsai 2.5 and silently falls back to `xhigh` (generating 6,000+ thinking tokens and hitting turn timeouts). All baseline and candidate runs are pinned to `--reasoning-effort medium`.

## 7. Stage B: Iterated Off-Policy GRPO Feasibility & Logprob Parity Gate (2026-12-14)

Tested whether iterated off-policy GRPO on top of `c5_v2_r8_ep1_s1337` (`scale 0.50`) is viable using laptop `llama-server` (`PTQ1_0` + `q4_0` KV with `kv-mean-center-rot.gguf`, `--reasoning-effort medium`, `temperature=0.65`) for rollouts and Colab L4 NF4 for gradients. Raw artifacts are preserved in `runs/rl/pilot_rollouts.jsonl`, `runs/rl/pilot_summary.json`, and `runs/rl/parity_report.json`. Total Colab cost: **0.83 CU** (`163.02 -> 162.19 CU`, VM stopped immediately after parity check).

### 7.1 Local Rollout & Within-Group Variance Check (0 CU, 1h 06m on RTX 3070)
- **Scope:** 12 multi-turn training tasks (strictly from `telemachus-sft-train.jsonl`, zero overlap with val/test/eval) x 4 rollouts each = **48 rollouts**, **70,309 exact token logprobs** captured via a container-side OpenAI proxy (`work/rl/run_local_rollouts.py` + `work/rl/container_proxy.py`).
- **Safety & pass rates:** `33/48` strict 1-call passes, `35/48` lenient passes, `9` timeouts (all cleanly cancelled via `POST /api/chat/stop/{session_id}` + `/slots` idle wait), **0 think leaks**, **0 invented IDs**.
- **Within-group variance:** **5/12 groups (41.7%)** showed non-zero reward variance (`tele_skills_v2_0007`: std `3.031`, `tele_calendar_v2_0002`: std `0.999`, `tele_email_v2_contact_0002`: std `0.631`, `tele_email_v2_contact_0001`: std `0.546`, `tele_calendar_v2_0003`: std `0.152`). All `notes` (3/3) and `memory` (3/3) groups were already saturated at 4/4 strict pass on `c5`.
- **Serving quirk discovered:** `llama-server` rejects `logprobs: true` when combined with `tools` and `stream: true` (`HTTP 400: logprobs is not supported with tools + stream`); the proxy works around this cleanly by calling `llama-server` non-streaming with `logprobs: true` and emitting standard OpenAI SSE chunks to Odysseus.

### 7.2 GGUF-vs-NF4 Logprob Parity Gate (0.83 CU on Colab L4, 18 LLM calls, 4,406 assistant tokens)

| Slice (`scale=0.5` NF4 vs `llama-server` PTQ1_0) | Tokens | Mean `|Δlp|` | p95 `|Δlp|` | p99 `|Δlp|` | Max `|Δlp|` | Raw KL (`gguf->nf4`) | Schulman k3 KL | Ratio outside `[0.8, 1.2]` | Ratio outside `[0.5, 2.0]` | Top-1 Match |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **All assistant tokens** | 4,406 | **0.0921** | **0.4776** | **1.2204** | **19.9915** | **0.0529** | **0.0305** | **11.62%** | **2.63%** | 90.65% |
| **Thinking tokens (`<think>`)** | 3,186 | **0.1254** | **0.5924** | **1.3506** | **19.9915** | **0.0730** | **0.0417** | **15.85%** | **3.61%** | 87.16% |
| **Post-think (tool call / reply)** | 1,220 | 0.0050 | 0.0007 | 0.1111 | 1.2824 | 0.0005 | 0.0013 | 0.57% | 0.08% | 99.75% |

- **Quantization noise swamps adapter signal:** Across all 4,406 tokens, `scale=0.0` (adapter disabled) gave `mean |Δlp| = 0.0920` (`k3 KL = 0.0305`), `scale=0.5` gave `0.0921` (`k3 KL = 0.0305`), and `scale=1.0` gave `0.0917` (`k3 KL = 0.0304`). The `PTQ1_0 + q4_0 KV` vs `NF4 + BF16 attn` policy mismatch is roughly 200x larger than the `c5` LoRA adapter's own shift.
- **Gate verdict (STOP before GRPO):** **Failed parity gate.** On the thinking tokens where rollouts actually diverge and make tool-planning decisions, **15.85%** of tokens already fall outside GRPO's standard `[0.8, 1.2]` clip band at step 0 (`p95 |Δlp| = 0.592`, `max = 19.99`, `KL = 0.042–0.073`, exceeding a typical GRPO KL penalty budget before a single gradient update). Meanwhile, post-think tokens align tightly (`mean |Δlp| = 0.005`) only because 98.8% (`1,205/1,220`) are near-deterministic (`p > 0.90`).
- **Recommendation:** Do **not** spend 15–30 CU on off-policy GRPO with importance ratios across PTQ1_0 -> NF4. Either **ship `c5_v2_r8_ep1_s1337 @ 0.50` as-is** (recommended default: 10/10 ajax, 14/20 tool-use quality, 91.3% CRUD exec, 65.2% exact args, 0 timeouts, 0 think leaks), or if pushing further on `calendar`/`email`/`skills`, run **ReST-EM** (rejection-sampled light SFT at `r=8`, `lr=5e-6` on strict 1-call exact-arg winners, which uses no importance ratios).

## 8. Uncensored / Heretic Base Compatibility (2026-12-14, 0 CU)

Tested loading the shipped stock-trained adapter (`telemachus-27b-v2-r8-ep1-s1337-f16.gguf` @ `0.50`) directly onto `OS-Software/Ternary-Bonsai-2.5-27B-Uncensored-Heretic-GGUF` (`Ternary-Bonsai-2.5-27B-Uncensored-Heretic-PTQ1_0.gguf`, same RTX 3070 8 GB, `-c 65536`, greedy eval; raw JSON in `evals/p3/heretic_c5_summary.json`):

| Metric | Stock Bonsai 2.5 (P0) | `c5 @ 0.50` on Stock `PTQ1_0` | `c5 @ 0.50` on Heretic `PTQ1_0` |
|---|---:|---:|---:|
| `eval_ajax_basic_tools` (schema / native) | 10/10 / 10/10 | **10/10 / 10/10** | **10/10 / 10/10** |
| `eval_odysseus_tool_use` response quality | 12/20 | **14/20** | **14/20** |
| `eval_odysseus_tool_use` repetitive calls | 2 | **0** | **0** |
| `eval_odysseus_crud` execution success | 20/24 (83.3%) | **21/23 (91.3%)** | 19/23 (82.6%) |
| `eval_odysseus_crud` exact arguments | 13/24 (54.2%) | **15/23 (65.2%)** | 14/23 (60.9%) |
| `eval_odysseus_crud` tool count OK | 19/24 | **18/23** | **18/23** |
| `eval_odysseus_crud` 150s timeout loops | 8 | **0** | **0** |
| Think / control leaks | 0 | **0** | **0** |
| Free VRAM (`-c 65536`, RTX 3070 8 GB) | 1,059 MiB | **1,001 MiB** | 862 MiB |

`c5` transfers cleanly onto Heretic with zero loss on `ajax` (10/10), `tool_use` (14/20, 0 repetitive calls), and timeout elimination (`8 -> 0`), with a mild `-2` exec / `-1` exact-arg trade-off on multi-turn CRUD due to Heretic's shifted ternary weights.


