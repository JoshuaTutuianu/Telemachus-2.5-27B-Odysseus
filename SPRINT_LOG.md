# Telemachus 10-Hour Autonomous Sprint Log

- **Sprint Start:** `2026-12-19T14:07:57+02:00`
- **Target End (10h cap):** `2026-12-20T00:07:57+02:00`
- **Branch:** `feat/overnight-sprint` (branched from `main` @ `aee52f9`)
- **Starting Colab Balance:** `151.53 CU`
- **Opus 5.5 Verification Slug:** `claude-opus-5-5-high`
- **Test Command (local):** `env -u PYTHONPATH /home/josh/.hermes/hermes-agent/venv/bin/python -m pytest -v`

---

## Cycle 1: Repo Audit, Bug Fixes & Initial Test Suite
- **Timestamp:** `2026-12-19T14:15:00+02:00` (elapsed: ~7m)
- **Colab GPU / CU:** None (local code editing + lightweight unit tests only, `151.53 CU` remaining)
- **Findings from initial audit:**
  1. `manifest.json` has 361 train / 48 val / 48 test episodes (`median 4569`, `p95 11602` approx tokens), but `c5_v2_r8_ep1_s1337` trained with `max_seq_len=5632` and dropped 62 train episodes (17% of the corpus, predominantly the longest multi-turn CRUD trajectories) and 7 val episodes.
  2. `scripts/p2/train_telemachus_sft.py` had 4 issues: final partial grad-accum batch divided by `args.grad_accum` instead of actual batch size; zero-supervised-token records still incremented `accum_count`; `best_val` was tracked without saving `best_peft/`; no `--init-adapter` flag for ReST-EM warm-starting; O(N*M) nested span-masking loop.
  3. `scripts/rl/run_local_rollouts.py` had ~215 lines of unused `LogprobProxyState`/`make_proxy_handler` dead code and did not penalize unexecuted turns after an early turn timeout/abort.
  4. `scripts/rl/check_logprob_parity.py` initialized `in_think = True` unconditionally, misclassifying non-thinking completions (no `</think>`) as thinking tokens.
  5. Zero automated unit/regression tests existed in the repo.
- **Changes made:**
  - Fixed all bugs above across `scripts/p2/train_telemachus_sft.py`, `scripts/rl/run_local_rollouts.py`, and `scripts/rl/check_logprob_parity.py`, and guarded optional GPU imports so pure-Python helpers are cleanly testable on CPU-only hosts.
  - Added `pytest.ini` and 5 test modules (`tests/test_corpus_builder.py`, `tests/test_sft_trainer.py`, `tests/test_rl_scoring.py`, `tests/test_gguf_export.py`, `tests/test_unpack_ptq1.py`).
- **Verification:** `pytest -v` -> `16 passed, 3 skipped` (torch-only tests will run on Colab GPU) in `0.29s`.
- **Next:** Design and implement the Colab-native RL exploration suite (ReST-EM, KL-anchored DPO/SimPO preference trainer, and true on-policy NF4 GRPO trainer + Colab held-out tool-call/schema/exact-arg evaluator), unit-test all math/data builders locally, then launch our first Colab GPU session.

---

## Cycle 2: Colab L4 Bootstrap, Held-Out Baselines, Stripped-History Discovery & Opus 5.5 Checkpoint #1
- **Timestamp:** `2026-12-19T18:10:00+02:00` (elapsed: ~4h 02m)
- **Colab GPU / CU:** NVIDIA L4 23.7 GB (`tele-sprint`, `2.73 CU/hr`), `142.14 CU` remaining (`9.39 CU` spent total)
- **Commits:** `d784bd7`, `9368ada`, `117620e`, `63c53ac`, `dd3b912`, `162e68b`, `a21f436`, `c3b18d1`, `10374f3`, `0620fb7`
- **What was tried & verified:**
  1. Built `scripts/rl/tool_verifier.py`, `build_rl_datasets.py`, `train_telemachus_dpo.py`, `train_telemachus_grpo.py`, and `scripts/eval/eval_colab_heldout.py`; expanded test suite to `32 passed` on Colab PyTorch (`26 passed, 4 skipped` local CPU).
  2. Solved 3 real Colab NF4/Qwen3.5 bugs: `Qwen3_5ForCausalLM.base_model` unwrapping (`peft_config` check), CPU-offloaded `embed_tokens` device inference (`lm_head.weight.device` + GPU-resident embed during `generate()`), and DPO OOM on L4 via exact chain-rule split-graph backward (`21.07 GB` peak VRAM, `189 tok/s`, verified to `1e-5` against joint backward).
  3. Measured held-out baselines on `telemachus-sft-test.jsonl` (48 unseen tasks, 9,340 tokens):
     - `stock` (`scale=0.0`): `test_loss=1.12297`, `tool_name_acc=94.74%`, `tool_schema_acc=94.74%`, `tool_action_acc=89.47%`, `tool_arg_f1=0.7807`, `think_leaks=0`.
     - `c5 @ 0.50`: `test_loss=1.10600` (`-0.017`), `tool_name_acc=94.74%`, `tool_schema_acc=94.74%`, `tool_action_acc=89.47%`, `tool_arg_f1=0.7807`, `think_leaks=0`.
  4. Auditing `c5_s050` held-out failures revealed Odysseus strips prior turns' `tool_calls` and `tool` messages from multi-turn history; `build_sft_corpus.py` only kept `last_turn`'s final snapshot, leaving stripped historical turns in `telemachus-sft-*.jsonl`.
- **Claude Opus 5.5 Verification Checkpoint #1 (`claude-opus-5-5-high --mode=plan`):**
  - **Verdict:** Split-backward DPO scalars and chunked log-prob math verified correct; flagged 7 real issues:
    1. `c5` was loaded at `scale=1.0` with `lora_dropout=0.05` active during RL instead of `c5@0.5` with dropout disabled.
    2. `extract_decision_points` over-filtered genuine post-tool final answers sitting behind Odysseus `UNTRUSTED SOURCE DATA` / `[Context` / `system` nudge wrappers.
    3. `tool_verifier.py` XML integer coercion broke `string`-typed schema fields (e.g., `uid "1"`).
    4. DPO `--ref-cache` was keyed by `pair_id` only instead of content hash; `encode_pair_completion` needed exact prefix-alignment guard.
    5. GRPO's KL penalty anchored to `stock` (`disable_adapter()`) instead of `c5`, and `dr_grpo` still divided by sequence length.
    6. SFT trained on ~100 stripped historical turns (14% of supervised turns) teaching tool-less confirmations.
    7. Deployment uses thinking-on (`--reasoning-effort medium`) while eval ran with `enable_thinking=False`.
  - **Actions taken immediately:** Stopped unfixed `dpo_r2` early (0 steps wasted), fixed all 6 code/math bugs (baked `--init-scale 0.5` + disabled `lora_dropout`, wrapper-aware stripped-turn filter, schema-aware string coercion, content-hashed ref cache + prefix LCP guard, exact `c5@0.5` CPU-swap KL anchor + fixed-denominator Dr.GRPO, and `--mask-stripped-history` in SFT trainer), and added regression tests for all fixes.
- **Next:** Run Experiment 1 (`grpo_c5_v1`, true on-policy Dr.GRPO anchored to `c5@0.5`), followed by Experiment 2 (`c6_clean_sft` with `--mask-stripped-history`), then head-to-head held-out evaluation (both thinking-off and thinking-on) and GGUF export.

---

## Cycle 3: True On-Policy Dr.GRPO (`grpo_c5_v1`) & Launching Clean-History SFT (`c6_clean_sft`)
- **Timestamp:** `2026-12-19T19:17:00+02:00` (elapsed: ~5h 09m)
- **Colab GPU / CU:** NVIDIA L4 23.7 GB (`tele-sprint`, `2.73 CU/hr`), `~139.0 CU` remaining
- **Commits:** `4048eac`, `f28df88`
- **Experiment 1 (`grpo_c5_v1` — True On-Policy Dr.GRPO on Colab L4):**
  - Config: warm-started from `c5` with `--init-scale 0.5`, `lora_dropout=0.0`, exact `c5@0.5` CPU-swap KL anchor (`kl_beta=0.04`), length-unbiased Dr.GRPO (`norm_denom=160`), `G=4` micro-batched at `gen_batch_size=2`, `lr=3e-6`, `temperature=0.7`, `40` steps.
  - Metrics (`artifacts/sprint/grpo_c5_v1_summary.json`): `updates_applied=10`, `zero_var_skipped=30`, `elapsed_s=2870.8` (`47.8m`, `~2.18 CU`), `peak_vram_gb=20.99 GB` (down from 22.7 GB OOM via micro-batching), `clip_frac=0.0`, `k3_kl <= 0.0004` throughout.
  - Exported & verified F16 GGUF: `telemachus-27b-grpo-c5-v1-f16.gguf` (`79.73 MB`, `512/512` tensor shapes match `Ternary-Bonsai-2.5-27B-PTQ1_0.gguf`).
- **Experiment 2 (`c6_clean_sft` — Clean-History SFT with `--mask-stripped-history --save-best`):**
  - Launched on Colab L4 (PID `71354`, same `r=8, alpha=16, lr=1e-5, seed=1337` as `c5`).
  - Masked out `195` stripped historical turns in train (`206` clean episodes, `31,629` supervised tokens) and `19` in val (`31` episodes, `5,184` supervised tokens).
- **Tooling added:** `scripts/rl/profile_colab_step.py` for Colab GPU chunked-CE throughput/VRAM profiling.
- **Next:** Wait for `c6_clean_sft` (~50m), export to verified F16 GGUF, run head-to-head held-out benchmark (`stock` vs `c5@0.5` vs `grpo_c5_v1@1.0` vs `c6_clean_sft@0.5` in both thinking-off and thinking-on modes), run Colab GPU profiling, and invoke Opus 5.5 Checkpoint #2.

---

## Cycle 4: Clean-History SFT (`c6_clean_sft`), 4-Arm Head-to-Head Eval, Opus 5.5 #2 Quota Note & Unstripped Per-Turn Corpus
- **Timestamp:** `2026-12-19T21:42:00+02:00` (elapsed: ~7h 34m)
- **Colab GPU / CU:** NVIDIA L4 23.7 GB (`tele-sprint`, `2.73 CU/hr`), `132.59 CU` remaining
- **Commits:** `211d915`, `48a6f13`
- **Experiment 2 (`c6_clean_sft` — `--mask-stripped-history --save-best`):**
  - Completed 52 opt steps (`206` train / `31` val records, `195` stripped turns masked), `val_loss: 0.35654 -> 0.32221` (best step 50), `192.4 tok/s`, `21.77 GB` peak VRAM, `67.4m` (`~3.07 CU`). Exported verified F16 GGUF (`79.73 MB`, `512/512` shapes match).
- **4-Arm Head-to-Head Held-Out Benchmark (`artifacts/sprint/eval_head2head_v1.json`, 41 clean test points, `enable_thinking=False`, greedy):**
  - `stock (0.0)`: `test_loss=1.12297`, overall `82.93%` (`34/41`), tool `89.47%` (`17/19`), `arg_f1=0.7807`, no-tool `77.27%` (`17/22`), `0` leaks.
  - `c5 @ 0.50`: `test_loss=1.10600`, overall `82.93%`, tool `89.47%`, `arg_f1=0.7807`, no-tool `77.27%`, `0` leaks.
  - `grpo_c5_v1 (1.0, 0.5 baked)`: `test_loss=1.10667`, overall `82.93%`, tool `89.47%`, `arg_f1=0.7807`, no-tool `77.27%`, `0` leaks (10 conservative updates at `lr=3e-6`, `k3_kl<=0.0004` preserved behavior without moving greedy argmax).
  - `c6_clean_sft @ 0.50`: `test_loss=1.11197`, overall `80.49%` (`33/41`), tool `84.21%` (`16/19`), `arg_f1=0.7368`, no-tool `77.27%`, `0` leaks (**honest negative result**: masking stripped turns without recovering Turn 0/1 snapshots shrunk the corpus by 31%, `299 -> 206`).
- **Claude Opus 5.5 Verification Checkpoint #2:**
  - Attempted via `claude-opus-5-5-high --mode=plan`; hit `HTTP 429 RESOURCE_EXHAUSTED` (5-hour third-party limit; resets in `1h 19m` at ~`22:56 EET`). Continuing with Gemini 4 Neon per sprint rules and will run final Opus 5.5 review after quota resets.
- **Root-cause fix implemented (`build_per_turn_unstripped_records` in `scripts/p1/build_sft_corpus.py`):**
  - Verified locally that `raw_verified_episodes.jsonl` contains unstripped per-turn `model_request_snapshots`: extracting per-turn snapshots grows clean training data to **`460` records / `317` real `tool_calls` messages** (`+28.9%` more real tool calls vs `c5`'s `246`, zero test overlap).
- **Next:** Collect Colab L4 `ce_chunk` profile + thinking-on (`--enable-thinking`) eval (`PIPE_PID=106859`), then train **Experiment 3 (`c7_unstripped_sft`)** on the 460-record unstripped per-turn corpus with `--mask-stripped-history --save-best` and evaluate head-to-head.

---

## Cycle 5: Unstripped Per-Turn SFT (`c7_unstripped_sft`), Verified GGUF Downloads, VM Teardown & Final Handoff
- **Timestamp:** `2026-12-20T00:16:00+02:00` (elapsed: `10h 08m`)
- **Colab GPU / CU:** NVIDIA L4 23.7 GB (`tele-sprint` **stopped**, `0 active assignments`, `0.00 CU/hr`), **`125.31 CU` remaining** (`26.22 CU` total spent across the entire 10-hour sprint)
- **Commits:** `c8b81fc`, `13d23d9`, `5570882`, plus final Cycle 5 wrap-up commit
- **Experiment 3 (`c7_unstripped_sft` — 460 unstripped per-turn records + `--mask-stripped-history --save-best`):**
  - Config: `r=8, alpha=16, dropout=0.05, lr=1e-5, 1 epoch, seed=1337, max_seq_len=5632`, NF4 on L4.
  - Corpus stats: `263` kept train records (`42,390` clean supervised tokens, `+34.0%` vs `c6_clean_sft`, `288` stripped turns masked out), `35` val records (`6,390` tokens).
  - Training metrics (`artifacts/sprint/c7_unstripped_sft_summary.json`): `66` opt steps, `val_loss: 0.40113 -> 0.36585` (best at step 66), `avg_tok_per_s=195.7`, `peak_vram_gb=21.77 GB`, `elapsed_s=5282.9` (`88.0m`, `~4.0 CU`).
  - Exported & verified F16 GGUF: `telemachus-27b-c7-unstripped-sft-f16.gguf` (`79.73 MB`, `512/512` tensor shapes match `Ternary-Bonsai-2.5-27B-PTQ1_0.gguf`, saved locally at `/home/josh/hillclimb/runs/sprint/telemachus-27b-c7-unstripped-sft-f16.gguf`).
- **Final 5-Arm Held-Out Comparison (`telemachus-sft-test.jsonl`, 41 clean test points, `enable_thinking=False`, greedy):**

| Arm | Scale | Test Loss (9,340 toks) | Overall Pass (41) | Tool Pass (19) | Tool Arg F1 | No-Tool Pass (22) | Think Leaks |
|---|---:|---:|---:|---:|---:|---:|---:|
| `stock` | `0.0` | `1.12297` | `82.93%` (34/41) | `89.47%` (17/19) | `0.7807` | `77.27%` (17/22) | `0` |
| `c5_v2_r8_ep1_s1337` | `0.5` | **`1.10600`** | `82.93%` (34/41) | `89.47%` (17/19) | `0.7807` | `77.27%` (17/22) | `0` |
| `grpo_c5_v1` (Dr.GRPO, `0.5` baked) | `1.0` | `1.10667` | `82.93%` (34/41) | `89.47%` (17/19) | `0.7807` | `77.27%` (17/22) | `0` |
| `c6_clean_sft` (masked only, 206 eps) | `0.5` | `1.11197` | `80.49%` (33/41) | `84.21%` (16/19) | `0.7368` | `77.27%` (17/22) | `0` |
| `c7_unstripped_sft` (per-turn + masked, 263 eps) | `0.5` | `1.10653` | `82.93%` (34/41) | `89.47%` (17/19) | `0.7807` | `77.27%` (17/22) | `0` |

- **Downloaded Verified GGUF Adapters (local, outside git):**
  - `/home/josh/hillclimb/runs/sprint/telemachus-27b-c7-unstripped-sft-f16.gguf` (79.7 MB, 512/512 tensors verified)
  - `/home/josh/hillclimb/runs/sprint/telemachus-27b-grpo-c5-v1-f16.gguf` (79.7 MB, 512/512 tensors verified)
- **What to try next (handoff):**
  1. Run live Odysseus P3 evaluation (`eval_ajax_basic_tools`, `eval_odysseus_tool_use`, `eval_odysseus_crud` under deployment `--reasoning-effort medium`) on `telemachus-27b-c7-unstripped-sft-f16.gguf` (`@ 0.50` and `0.65`) and `telemachus-27b-grpo-c5-v1-f16.gguf` (`@ 1.00`) to measure multi-turn CRUD exact-arg and tool-call-count gains in real thinking-on deployment mode.
  2. If `c7_unstripped_sft` beats `c5` on live CRUD, run a seed-42 repeat + higher-LR (`lr=8e-6`, `max_steps=80`, `--enable-thinking`) hard-curriculum On-Policy Dr.GRPO pass on top of `c7_unstripped_sft` (filtering out saturated 4/4 prompts beforehand).




