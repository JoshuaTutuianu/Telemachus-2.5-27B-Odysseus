# Telemachus — a Bonsai 2.5 successor to Ajax, tuned for the Odysseus harness

> Planning only. Nothing in here has been executed yet beyond read-only recon.
> Working copy of the cloned harness: `~/hillclimb/odysseus` (dev, v0.20.19).
>
> **Compute is no longer a blocker.** A Google AI Pro subscription carries 200 Colab compute units a
> month (~13 h of A100). The budget, the three-month programme and the session runbook live in
> `COMPUTE-WORKFLOW.md`; §4 below is the earlier costed-from-scratch version, kept for the reasoning.

**Goal:** produce an openly published, reproducible Odysseus-native agent model that is
demonstrably better than stock Bonsai 2.5 27B inside the harness — and, once Ajax's weights
exist, measurable against Ajax itself.

**Naming:** Ajax was Odysseus' rival; Telemachus is his son. `Telemachus-2.5-27B-Odysseus`
is the working name. Nothing in the repo uses PewDiePie/Ajax branding.

---

## 1. What recon established (facts, with sources)

| Thing | Fact |
|---|---|
| Ajax | Qwen3.5-9B SFT on ~2,000 successful Odysseus traces + RL (16 rollouts/task), refusal ablated with Heretic. **Weights not released** as of 2026-11-30; only `data.pewdiepie.com` exists. |
| Odysseus | `odysseus-dev/odysseus`, AGPL-3.0-or-later, Python/FastAPI, 96k stars, `HARNESS_VERSION 0.20.19`, default branch `dev`, ~2,258 Python files. |
| Harness internals | `src/agent_loop.py`, `src/turn_contract.py`, `src/tool_schemas.py`, `src/tool_parsing.py`, `src/model_capability_readers/llamacpp.py`, 14 tool families (search/browser, notes, calendar, email+contacts, tasks, memory, documents, skills, shell/files, research, cookbook, UI, switching, general). |
| **The harness ships an SFT pipeline** | `scripts/cook_sft_alex_conversations.py`, `build_*_teacher_sft.py`, `run_sft_overnight_fixture_flows.py`, `judge_seeded_harness_replay.py`, `assemble_sft_clean_corpus.py`, `sanitize_trace_artifacts.py`, plus `docs/ODYSSEUS_SFT_ALEX_CORPUS.md` (596 conversation flows, 3,258 teacher seeds across the 14 families). |
| **The harness ships evals** | `scripts/eval_ajax_basic_tools.py`, `eval_odysseus_tool_use.py`, `eval_odysseus_everyday_live_hard.py`, `eval_odysseus_contextual_tool_use.py`, `eval_odysseus_crud.py`, `eval_followup_domain_continuity.py`, `summarize_odysseus_eval_delta.py`. |
| Bonsai 2.5 | `prism-ml/Ternary-Bonsai-2.5-27B-GGUF` + `-mlx-2bit`, Apache-2.0, 5.93 GB, Qwen3.8-27B base, 262K context, PTQ1_0/PQ2_0/Q2_0, optional MTP head. Reports 73.9 τ³-bench, 75.6 SWE-bench Verified, 82.2 avg on AppWorld+τ³. |
| Precedent: harness LoRA | `gragonses/Ternary-Bonsai-2.5-27B-OpenCode-LoRA-v4b7`: rank-8 LoRA on the **unpacked** base loaded NF4, r=8/α=16/dropout 0.05 on all 7 projections, lr 1e-5, 1 epoch, 4k window, assistant-only loss, ~571 trajectories + 25–30% self-anchors, trained on **one 24 GB RTX 3090**, exported as f16 GGUF LoRA, applied with `--lora-scaled file:0.5`. Honest result: ties stock accuracy, −32% turns. |
| Ternary fine-tuning physics | `athatheo/tri-bonsai` (LoTA-QAF port): flipping even ~4k codes moves GSM8K; ~20k flips (0.0014% of weights) collapses generation to 2%. SFT on ternary caps at ~+2pp; **GRPO on a frozen base + FP16 LoRA side-car gave +7.05pp math / +18.8pp code**. Conclusion: never raw-fine-tune ternary codes. |
| SFT data quality | Independent Bonsai-8B QAT experiment: lowest training loss produced the *worst* agent (style mimicry of logs). Only verified-success trajectories helped. |

What this means: the "hardest part" (harness tuning) is materially easier than feared,
because Odysseus already contains the corpus builder, the fixture backends, the replay
judge and the evals that Ajax was built with. What we do **not** have is compute.

---

## 2. The architecture decision

**Freeze the ternary base. Train an FP16 LoRA side-car. Never re-ternarize.**

```
PTQ1_0 ternary base (5.9 GB, untouched)
        +
LoRA r=8..16 on q/k/v/o/gate/up/down  (≈40–90 MB, f16 GGUF)
        ↓
llama-server --lora-scaled telemachus.gguf:0.5   (PrismML fork)
        ↓
Odysseus → OpenAI-compatible endpoint (llamacpp capability reader)
```

Why not merge: the ternary grid has almost no slack (tri-bonsai measured the collapse
cliff). Merging an adapter into codes destroys the model. Why not full fine-tune: 54 GB
unpacked FP16 base, no local disk/VRAM for it, and QAT on ternary is a research project
with published negative results.

The LoRA is trained against the **unpacked FP16 view** of the same checkpoint (loaded 4-bit
NF4), which is exactly what the 3090 precedent did, and which keeps LoRA math in fp32 so
the adapter transfers onto the packed GGUF at inference.

Fallback if adapter transfer turns out lossy: ship the adapter for the MLX-2bit build, and
document the GGUF scale that best reproduces it. Verified by a parity test at load time.

---

## 3. Phases

### P0 — Stand the harness up and freeze the target (½ day, no accounts)

1. `docker compose up -d --build` in `~/hillclimb/odysseus` on Debian; admin password from
   `docker compose logs odysseus`. Verify `http://localhost:7011` healthy.
2. Register two providers: laptop `llama-server` (stock Bonsai 2.5) through the existing
   bonsai-tunnel, and a cloud teacher endpoint.
3. Dump exactly what the model sees for one turn per family: system prompt, offered tool
   JSON schemas, tool-result rendering, turn-termination rules. Save under
   `~/hillclimb/captures/`. This artifact *is* the training format; everything downstream
   keys off it.
4. Read `eval_ajax_basic_tools.py` and `eval_odysseus_tool_use.py` end to end and write the
   invocation contract (args, fixtures, pass criteria, cost per run).
5. **Pre-register the ship bar** in `EVAL.md` before any training:
   - Gate A (no regression): `eval_ajax_basic_tools` + `eval_odysseus_crud` pass set ⊇ stock.
   - Gate B (the win): +2 tasks on a 40-task held-out harness suite at greedy decoding,
     with `tool_error_rate` ≤ stock and zero invented IDs.
   - Gate C (efficiency): ≥20% fewer turns on tasks both models pass.
   - Zero ` thinking` leaks; zero hallucinated note/event/email IDs.
6. Baseline runs of stock Bonsai 2.5 on A/B/C, three seeds where sampling is allowed.
   Numbers land in `EVAL.md`; without them there is no "successor" claim.
   (If running local eval scripts on Debian outside Docker, use a `uv` venv or `env -u PYTHONPATH`.)

Exit: harness reachable, captures saved, baseline table written.

### P1 — Corpus (2–3 days, mostly compute-light)

Use the harness's own pipeline; do not invent a data format. Run any local Python scripts on Debian inside a `uv` venv or with `env -u PYTHONPATH` to avoid the stray Python 3.14 `PYTHONPATH` leak.

1. Curate seeds: `curate_public_search_seed_cases.py`, `select_sft_expansion_seeds.py`,
   family-balanced across the 14 families (target ~600–900 flows, weighted to
   email/calendar/notes/search because that is Ajax's pitch).
2. Cook conversations against **fixtures only** (`manage_sft_fixture_state.py`,
   `odysseus_dev` fixture mode): no real IMAP, no real CalDAV, no user data.
3. Trajectory source policy — three tiers, in this order:
   - **T1 self-generated:** stock Bonsai 2.5 attempts, kept only when
     `judge_seeded_harness_replay.py` says the task actually completed (rejection
     sampling). Legally clean, matches tri-bonsai's finding that self-sampled successes
     beat imitation.
   - **T2 teacher-seeded:** teacher model writes *task intents and rubrics*, not solution
     traces; student solves, verifier filters. Avoids the distillation-ToS trap that got
     PewDiePie banned.
   - **T3 teacher traces:** only if T1+T2 under-fill a family, and only with a provider
     whose terms permit training. Decision required (see §7).
4. Repair and hygiene: `repair_sft_corpus_with_kimi.py`, `filter_sft_seed_hygiene.py`,
   `sanitize_trace_artifacts.py`; strip paths, hostnames, API keys, emails, real names.
5. Shape the data to the harness contract: assistant-only loss, no leaked reasoning,
   35–50 tokens of visible rationale before each tool call (the 3090 precedent's finding),
   4096-token window, 25–30% stock self-anchors to hold base behaviour.
6. Split: 80/10/10 by *task*, not by turn, so held-out tasks never leak.

Exit: `~/hillclimb/data/telemachus-sft.jsonl` + manifest with per-family counts and a
dedupe/leak report.

### P2 — Training (rented GPU, hours not weeks)

1. Provision: 1× RTX 3090/4090 24 GB (or A100 40 GB if budget allows). Disk ≥120 GB for
   unpacked base + checkpoints.
2. Build the unpacked FP16 view from `PTQ1_0` (PrismML codec / `-unpacked` equivalents);
   sha256 against the GGUF's `presets` manifest before training.
3. Train SFT: r=8, α=16, dropout 0.05, all 7 projections, lr 1e-5, 1 epoch, chunked
   cross-entropy, `expandable_segments:True`. Log VRAM, loss, and a *fixed* 20-task dev
   slice every N steps so we can see style-mimicry drift.
4. Export adapter to f16 GGUF (`llama.cpp` `convert_lora_to_gguf.py`), plus the raw
   safetensors adapter for MLX/torch users.
5. **Stage B (only if P3 shows headroom):** GRPO on the frozen base with a verifiable
   in-harness reward (replay judge pass/fail, +penalty for invented IDs and extra turns).
   Roll out at T≈0.6–0.7; ternary models degenerate at ≥0.9. This is where capability
   gains over SFT come from, per tri-bonsai.
6. Scale sweep at eval time: 0.35 / 0.5 / 0.65 / 1.0. Pick by Gate B, not by loss.

Exit: 2–4 candidate adapters, each with a loss curve and a dev-slice score.

### P3 — Evaluation (the part that decides whether the repo is honest)

1. Run Gate A/B/C on the held-out suite for every candidate, greedy, same machine, same
   power limit, same sampling flags.
2. Ablations: stock; +SFT; +SFT+RL; adapter at 4 scales; a random-LoRA control (proves the
   gain is not from adding parameters).
3. Failure taxonomy, not just a number: invented IDs, wrong tool family, premature
   termination, think leaks, follow-up amnesia, email UID reuse. `summarize_odysseus_eval_delta.py`
   plus hand audit of 20 failures.
4. If Ajax weights appear mid-project, add the head-to-head and say plainly what it shows.

Exit: `RESULTS.md` with the full table and every negative result kept in.

### P4 — Abliteration (optional, separate artifact, your call)

Ajax is abliterated; parity means offering it. Two ways, in order of safety:

- **Runtime rank-1 projection LoRA** (proven for 2.5 by `OrcaBonsai2.5`; base ternary
  weights untouched, `--lora-scaled ...:0/1` toggles strength). Cheap, reversible, and it
  cannot damage the tuned adapter.
- **Heretic on the unpacked base, then LoRA-ify** — expensive, and re-merging into ternary
  is dangerous; only if runtime projection is judged insufficient.

Shipped as a *separate* optional adapter so the main model stays clean, with an explicit
note on what was removed and what was retained (Ajax kept harm-to-self/others refusals).

### P5 — Publish

- HF model repo `Telemachus-2.5-27B-Odysseus`: f16 GGUF LoRA, safetensors adapter, model
  card (base, recipe, hyperparameters, eval table, limitations, license Apache-2.0,
  attribution to PrismML), one-command llama-server line, exact `--lora-scaled` scale.
- HF dataset repo: the scrubbed trace corpus + manifest + filter code, so the data claim is
  auditable. This is the piece Ajax still does not have.
- GitHub repo `telemachus`: data builder wrappers, training scripts, GGUF export, eval
  runner, `RESULTS.md`, `EVAL.md`. Apache-2.0; it talks to Odysseus over HTTP only, so no
  AGPL code is vendored.
- Optional: PR to Odysseus adding a `Telemachus` entry to the cookbook/model presets.

### P6 — Serve on your hardware

llama-server with `--lora-scaled`, `-c 65536`, q4 KV, `--reasoning-format deepseek`,
`--min-p 0`; verify 500 MiB VRAM headroom and read true `tg` from `slot print_timing`.
Write `AGENT-NOTES.md` next to the install and a wiki entity page, per the Bonsai skill.

---

## 4. Compute and cost

| Option | Fit | Cost |
|---|---|---|
| RTX 3090/4090 24 GB (Vast.ai/RunPod) | exactly the precedent; ~22 GB peak at 4k | ~$0.20–0.45/h; SFT ~6–12 h → **$3–15**; with RL ~2× |
| A100 40 GB | comfortable, faster, allows 8k window | ~$1.0–1.5/h → $10–25 |
| Google AI Pro → Colab (A100 80 GB, unguaranteed) | **covered by the existing subscription**; ~13 h of A100 per month at ~15 CU/h | €0 marginal |
| Your 3070 8 GB | **cannot** hold 27B NF4 + 4k activations; eval/serving only | free |
| Debian i5 | harness host + data work; no training, no 54 GB unpacked base | free |

Recommendation: one 24 GB rental, two sessions (SFT, then RL if warranted). Total under $30.

### Addendum 2026-12-07: the Google AI Pro subscription already carries Colab compute

Checked against Google's own pages today:

- Since 22 Sep 2026, paid Google AI plans include Colab benefits. AI Pro = **200 Colab compute units/month**, Colab Pro-level hardware, applied automatically to the same account, no signup step. Romania is on the supported-country list. Free trials of a Google One plan do **not** get them. (developers.googleblog.com "Colab is now part of your Google AI plan"; Colab FAQ; support.google.com/googleone/answer/16105039)
- Google publishes no units-per-hour rate. Two independent measurements put **A100 80 GB at ~15 CU/h**, so 200 CU ≈ **13 hours of A100**, or ~110 hours of T4 at 1.76 CU/h. The viral "200 CU = 30 h on A100" figure comes from a single outlet at ~7 CU/h and does not match the other measurements.
- **AI Pro does not include background execution** (Ultra only), the session cap is 12 h, and the GPU model is a lottery: "priority access to faster accelerators", with "Premium GPU access" reserved for Ultra. You may ask for an A100 and get an L4 or T4.
- GPU VM disk is roughly 147 GB, enough for the 54 GB unpacked base plus checkpoints, not comfortable.

What this changes:

- **Stage A SFT is now payable without new money.** 800 flows × 4k window fits easily inside one month's units.
- **Measured L4 rate (2026-12-13 update):** On `tele-p2-27b`, the L4 runs 27B NF4 LoRA at ~176 to 180 tok/s and only **2.73 CU/hr** (~3.6 CU per 1-epoch 272-episode run), so 200 CU/month buys ~73 hours of L4 training. That means we have far more CU headroom than originally assumed and should aim to use as much of the monthly allowance as possible on high-leverage training (bigger 700 to 1,000+ episode corpora, multi-epoch and `r=16`/`r=32` sweeps, 2-seed repeats, and a laptop-rollout GRPO pilot at ~15 to 40 CU) while keeping evals and rollouts free locally and validating against P3 task metrics rather than chasing loss. See `COMPUTE-WORKFLOW.md` §8 for the full breakdown.
- **Access from Debian via Antigravity and `google-colab-cli`, not the browser.** Both `google-colab-cli` and the official Antigravity Colab plugin (`googlecolab/google-colab-cli`, bundling the `colab-operator` skill and `colab-mcp`) are installed on Debian. Initial Colab OAuth2 login triggers automatically on the first CLI command (`colab auth` is only for GCP services like BigQuery or GCS). `colab usage` checks your CU balance and burn rate directly, `colab drivemount` mounts Google Drive (accessible from Antigravity via the already-connected `gdrive` plugin for checkpoint recovery), `colab ssh` works over WebSocket, and `colab run --gpu A100 --high-mem train_sft.py` provisions a VM, runs the script, and tears it down automatically when done. For interactive multi-step sessions, `colab new --gpu A100 -s tele`, `colab exec -s tele -f train_sft.py`, `colab download -s tele outputs/ ./`, and `colab stop -s tele` still work without keeping a browser tab open. Checkpoint to Drive every N steps anyway: termination on unit or quota exhaustion is abrupt.
- Prefer the 80 GB A100 over the 40 GB if both are offered, since the unpacked FP16 view plus 4k activations is the tight part.

---

## 5. Subagent plan (Antigravity + `opencode-worker` MCP pinned to `opencode-go/deepseek-v4.1-flash`)

Parallel, isolated coding/data streams dispatched via `opencode_run` (passing `worktree` when multiple workers run in the same git repo), while planning, architecture, and final diff/eval review stay in the primary Antigravity agent. Working directories under `~/hillclimb/work/<stream>/`:

- **S1 harness-format:** read `agent_loop.py`, `turn_contract.py`, `tool_schemas.py`,
  `tool_parsing.py`; produce the canonical message/tool-schema spec used by training.
- **S2 corpus:** drive the seed→cook→replay→judge pipeline on fixtures; own `data/`.
- **S3 training:** Colab/rental box, unpack/verify, SFT, export, VRAM/loss logs.
- **S4 eval:** own `EVAL.md`, run all gates, failure taxonomy, no tuning of the model.
- **S5 packaging:** HF/GitHub repos, model card, dataset card, license audit.
- **S6 abliteration (optional):** runtime projection adapter, isolated from S3/S4 outputs.

S4 is deliberately firewalled from S3 so the evaluator cannot see what the trainer hoped
for. Every stream writes to its own dir and appends to a JSON status file; the primary Antigravity agent aggregates.

---

## 6. Risks

| Risk | Mitigation |
|---|---|
| Adapter trained on NF4 unpacked does not transfer cleanly to PTQ1_0 | parity test at scale 0 (byte-identical logits to stock) before any eval; if it fails, ship the MLX-2bit artifact and document GGUF scale |
| SFT teaches log-mimicry, not solving (measured failure mode) | verified-only data, self-anchors, dev-slice per N steps, ship bar on task success not loss |
| Too little data for 27B | 600–900 verified flows; if a family is thin, mark it and exclude it from the claim |
| Overfitting the harness evals | held-out split by task, random-LoRA control, report all negative results |
| Distillation ToS (the thing that got PewDiePie banned) | T1 self-generated first; teacher for seeds/rubrics only; no third-party solution traces unless terms allow |
| AGPL contamination | pipeline talks HTTP to Odysseus; nothing vendored; ours stays Apache-2.0 |
| Laptop is the only serving box and you use it | eval windows agreed in advance; restart path documented and restored |
| "Successor to Ajax" overclaim | compare to stock 2.5 always; compare to Ajax only if weights exist; the card states the base is 27B ternary, not a re-train of Ajax |

---

## 7. What I need from you

**Blocking — I cannot proceed past P1 without these:**

1. **Compute money, mostly resolved 2026-12-07.** The AI Pro to Colab allowance covers one SFT run per month (see §4 addendum and `COMPUTE-WORKFLOW.md` §4), so P2 Stage A is unblocked without new spend. The RL stage needs either banked units and laptop rollouts, or a top-up. No decision needed from you to start.
2. **Hugging Face write access.** Run `hf auth login` yourself on Debian (which writes
   `~/.cache/huggingface/token`, picked up automatically by all CLIs and Python scripts).
   Do not send the token in chat. Then tell me the account name so I can create
   `Telemachus-2.5-27B-Odysseus` and the dataset repo.
3. **GitHub auth.** `gh auth login` (device flow) on this box, then I can create and push
   the repo. Also: personal account or a new org?
4. **Abliteration: yes / no / separate adapter.** It is your name on the repo and it changes
   what the model will do. My recommendation is a separate optional adapter, not baked in.
5. **Data policy.** Confirm T1-first (self-generated + verifier, legally safe) or allow
   teacher solution traces (faster, ToS risk). I recommend T1/T2 only.

**Needed but not blocking yet:**

6. Permission to stop/restart the laptop `BonsaiServer` task and change its model/flags
   during eval windows, and permission to bind the bonsai-tunnel during those windows.
7. Whether I may run `docker compose up` on Debian and leave Odysseus running on :7011.
8. Whether you want unattended overnight progression (using Antigravity `/schedule` for
   in-session timers or the `agy-cron` skill for persistent `systemd --user` timers with
   Telegram/Discord reporting) or checkpoint-by-checkpoint approval.
9. A hard deadline or "explore as far as it goes" — this changes how much I invest in RL.

---

## 8. Open questions the plan deliberately leaves open

- Does Odysseus' llama.cpp capability reader auto-detect `--lora` support, or does the
  adapter need registering as a separate model entry? (P0, read `model_capability_readers/llamacpp.py`.)
- Is the τ³/AppWorld tool-call format close enough to Odysseus' JSON schemas that base
  capability carries over, or do we need schema-translation few-shots? (P3 ablation.)
- Does the 27B ternary have enough spare capacity for a 4k-window harness style, or does the
  adapter need to stay at rank 8 to avoid destabilising it? (P2 sweep.)
- Whether GRPO's verifiable reward can be made cheap enough to run at all: each rollout is a
  full multi-turn harness episode, so one GRPO step is minutes, not seconds. Budget decides.

---

## 9. Definition of done

A stranger can, from the GitHub README alone: install Odysseus, pull the HF adapter, run the
documented llama-server line, run the eval suite, and reproduce a table that shows the tuned
model beating stock Bonsai 2.5 on the pre-registered ship bar with a stated failure taxonomy
— and can see every negative result on the way there.