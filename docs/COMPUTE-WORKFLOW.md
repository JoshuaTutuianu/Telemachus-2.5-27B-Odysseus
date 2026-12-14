# COMPUTE-WORKFLOW: spending the Google AI Pro Colab quota on Telemachus

Written 2026-12-07. Read this before PLAN.md §4, which was costed on the assumption that no
compute was available. This file is the operative budget and the runbook; PLAN.md keeps the
model, data and eval design.

## 1. What we have

| Thing | Value |
|---|---|
| Entitlement | Google AI Pro, active, paid (not a trial) |
| Colab units | 200 per month, applied automatically, Romania is a supported country |
| Unit lifetime | 90 days, so allowance banks up to roughly 600 at the end of a third month |
| Cards offered | T4, L4, A100 40/80, H100, subject to availability. Not guaranteed. |
| Measured rate | A100 ~15 CU/h (two independent measurements), L4 **2.73 CU/h** (measured 2026-12-13 on `tele-p2-27b`), T4 ~1.76 CU/h |
| 200 CU buys | ~13 h A100 (honest range 13-28 h), **~73 h L4** at 2.73 CU/h, ~110 h T4 |
| Session cap | 12 h, all tiers. AI Pro has no background execution. |
| GPU VM disk | ~147 GB, of which the 54 GB unpacked base is a third |
| Access path | `google-colab-cli` + Antigravity `google-colab` plugin (`colab-operator` skill + `colab-mcp`) from Debian; `gdrive` plugin recovers Drive checkpoints if preempted |

Sources: developers.googleblog.com "Colab is now part of your Google AI plan" (22 Sep 2026),
research.google.com/colaboratory/faq.html, support.google.com/googleone/answer/16105039,
colab.research.google.com/signup. Rate corroboration in the `cloud-gpu-rental` skill reference.

Not included: background execution (Ultra only), a guaranteed GPU model, root, or a public
endpoint. A Colab runtime is a batch target, not a server. `colab ssh` (WebSocket SSH) and
`colab usage` (CU balance and burn-rate check) are available.

## 2. The one rule

**Spend units on gradient steps. Nothing else.**

Everything that is not a backward pass belongs on the Debian box or the laptop: corpus building,
fixture replay, judge scoring, eval runs, scale sweeps, GGUF export checks, failure taxonomies.
Those are free and they are where the quality comes from. The quota's only job is to move weights.

Two consequences worth stating, because they are the whole design:

1. **Rollouts are free.** The laptop already serves Bonsai 2.5 27B at 127.0.0.1:8081 through
   `bonsai-tunnel`. A GRPO rollout is inference, so it belongs there. Only the gradient step needs
   the A100. This is what makes any RL at all affordable inside 200 units a month.
2. **Iteration is free up to the point of training.** Failure taxonomies, data fixes and eval
   sweeps cost laptop wall time, not units. So the loop can be tight even though the budget is not.

## 3. Budget in hours, not dollars

Per stage, on an A100 80 GB. Ranges, not point estimates. Convert by dividing by 15.

| Stage | GPU h | CU | Notes |
|---|---|---|---|
| Smoke check (session 0) | 0.2-0.25 | 3-5 | `colab usage` checks CU balance/rate; 10-15 min GPU check for card, VRAM, and 27B NF4 tok/s. |
| 9B dry run, QLoRA on Qwen3.5-9B | 0.5-0.75 | 8-11 | 800 flows, no unpacking, bf16. Validates format, export, eval loop. |
| 27B SFT candidate, first of a session | 2-4 | 30-60 | 54 GB download, unpack, one epoch, export, parity test |
| 27B SFT candidate, next in same session | 1.5-3 | 22-45 | setup already warm on the volume |
| Local eval, dev slice or full gates | 0 | 0 | laptop llama-server plus Debian judge |
| 27B seed repeat of a winning config | 1.5-3 | 22-45 | needed for any claim that survives scrutiny |
| GRPO pilot, rollouts on laptop | 2-4 | 30-60 | 150-300 steps, adapter sync every N steps |
| GRPO with rollouts on the GPU | 60+ | 900+ | out of scope. Do not start it. |
| Serving / demos | 0 | 0 | laptop, as today |

Missing an A100 and landing on an L4 doubles the wall clock per run but roughly halves the units
per hour, so the monthly allowance buys about the same number of runs. It is slower, not fatal.
Landing on a T4 is fatal for the 27B at 4k: abort.

## 4. The workflow, three months

Banking is only worth it if the later sessions are actually planned, so this is written as a
programme, not a wish list.

### Month 1: measure, then prove the pipeline

1. **Session 0, 10 to 15 min (~3 to 5 CU).** A100. Run `colab usage` for balance and burn rate without burning an hour. Spin up the runtime, check `nvidia-smi` first (abort if not A100), and run a short torch smoke test. Record: card, VRAM, tokens/s for a 4k forward+backward on the 27B NF4 view, and units burned. This short session de-risks every forecast below.
2. **Session 1, 1 h.** 9B dry run: QLoRA on Qwen3.5-9B over the corpus built in P1 offline.
   Export the adapter, load it in the laptop llama-server, run one gate. If the adapter does not
   change behaviour end to end, fix the pipeline here for 10 units rather than at 27B for 60.
3. **Session 2, 4 h.** Two 27B candidates in one sitting: current recipe, then a second with the
   one data change you believe in most. Export both, `colab download` the adapters, stop.
4. **Offline, free.** Full gate eval on both candidates at four adapter scales, plus stock
   baseline if not already in EVAL.md. Write the failure taxonomy.

Expected state: two candidates, a measured tok/s baseline, a working export path, and a taxonomy naming what is actually broken. Roughly 80 to 100 units spent.

### Month 2: iterate on what the taxonomy says

Nothing in this month happens before the taxonomy exists. The failure list picks the change.

1. **Session 3, 4 h.** Candidate 3, built from the top failure class (usually invented IDs or
   premature termination, occasionally tool-family routing). Optionally a rank-16 variant if rank
   is the suspected ceiling.
2. **Session 4, 3 h.** Seed repeat of the best candidate, plus candidate 4 if the failure list has
   a second clear item.
3. **Offline.** Gates again, then the scale sweep. Pick the ship candidate by Gate B, never by loss.

Expected state: one candidate that either clears the pre-registered bar or fails it honestly, with
two seeds behind the claim.

### Month 3: bank, then the one expensive experiment

Two options, chosen by what month 2 showed. Do not do both.

- **If SFT is still improving:** spend the banked units on a bigger, longer run. 2,000+ verified
  flows, 2 epochs, 8k window if the data supports it. This is the highest-value use of a large
  balance because the data is free and the ceiling is capacity, not time.
- **If SFT has plateaued:** the GRPO pilot. Rollouts on the laptop llama-server, judge on Debian,
  gradient steps on the A100, adapter pushed to the laptop every N steps. Expect it to be flaky;
  timebox it to one session and keep the SFT adapter as the shipped artifact regardless.

Expected state: either a better SFT model or a documented negative result on RL. Both are
publishable. A negative result honestly reported is worth more than a vague claim.

### What is deliberately not in the budget

Serving, demos, logprob-parity checks that can run locally, corpus generation, judge runs, and
anything a CPU can do. If a task appears that needs the GPU for reasons other than a backward
pass, write it down here before spending units on it.

## 5. Session runbook

```bash
# once, on Debian (already installed; first colab command triggers OAuth2 login; colab auth is only for GCP)
uv tool install google-colab-cli
agy plugin install https://github.com/googlecolab/google-colab-cli
colab usage                              # check CU balance and burn rate without starting a VM

# per session, inside tmux so the process outlives the ssh connection
colab new --gpu A100 -s tele
colab status -s tele                     # note card and RAM before believing anything
colab drivemount -s tele                 # mount Google Drive (/content/drive) for checkpoints
colab exec -s tele -f probe.py           # nvidia-smi, balance note, torch smoke
colab install -s tele -r requirements.txt
colab exec -s tele -f train_sft.py -- --config cfg/candidate3.yaml
colab exec -s tele -f export_lora.py
colab download -s tele outputs/ ./runs/2026-12-07/
colab stop -s tele                       # always. idle sessions burn units.

# safe auto-teardown alternative for unattended single-script runs:
colab run --gpu A100 --high-mem train_sft.py -- --config cfg/candidate3.yaml
```

Non-negotiable in the training script:

- checkpoint to mounted Drive every 50 steps, and resume from the last checkpoint on start;
- print the adapter scale-0 parity check before the first step, so a broken unpack fails in minute
  five rather than hour three;
- log tokens/s and VRAM to a file that gets downloaded, so the next budget is measured, not guessed;
- size each run at 8 h or less of wall clock. The 12 h cap plus preemption makes a 12 h run a coin
  flip, and unit exhaustion terminates without warning.

## 6. Gates

Promote a candidate to "ship" only on all of: Gate A no regression on the existing pass set, Gate B
+2 tasks on the 40-task held-out suite at greedy decoding, Gate C 20% fewer turns where both models
pass, zero think leaks, zero invented IDs. Definitions live in EVAL.md and are pre-registered.

Kill the RL pilot if any of: the replay judge cannot produce a reward that correlates with human
spot checks on 20 examples, adapter sync to the laptop cannot be made reliable inside one session,
or the monthly allowance cannot cover 100 steps.

Kill the 27B SFT line and ship the 9B instead if three candidates in a row fail Gate B with the
same failure class. A 9B that clears the bar is a better artifact than a 27B that does not, and it
is ten times cheaper to iterate.

## 7. Anti-patterns that would waste the quota

1. Training before the eval baseline exists. Then no result is interpretable and the units are gone.
2. Training before the 9B dry run. Most first-run failures are pipeline failures, not model failures.
3. Running evals on the GPU. They are free locally and they are the thing you will repeat most.
4. Sizing a run at the 12 h cap.
5. Chasing loss instead of task success. Measured failure mode: lowest loss produced the worst agent.
6. Multiple candidates in one session without downloading each adapter as it finishes.
7. Starting GRPO because it is exciting. Start it because SFT plateaued and the reward is verifiable.
8. Reporting one seed as a result. Two seeds minimum, and the negative results kept.

## 8. Measured L4 reality and expanded CU strategy (added 2026-12-13)

Live P2 runs on `tele-p2-27b` (NVIDIA L4, 23 GB VRAM) measured a burn rate of **2.73 CU/hr** and ~176 to 180 tok/s on 27B NF4 LoRA (`c1_r8_ep1` took 1h 19m and ~3.6 CU; `c2_r16_ep1` took ~1h 22m and ~3.7 CU). After the 9B dry run plus both 27B candidates, over 190 CU remain in the current monthly allowance, which is roughly 70 hours of L4 training time.

We have far more usable compute than originally assumed. Rather than rationing tiny 1-epoch runs, the goal is to put as much of the monthly CU allowance to work as possible to maximize model quality, while staying disciplined about efficiency: spend CU only on gradient steps and high-leverage experiments, keep all evals and rollouts free on the laptop/Debian, and never chase lower SFT loss blindly before checking task performance in P3.

High-leverage ways to spend the remaining CU (in priority order after P3 validates `c1`/`c2` transfer and identifies the real failure modes):

1. **Expand the corpus and run larger SFT sweeps.** P1 produced 272 training episodes and left several families thin (`shell_files`: 1, `cookbook_admin`: 1, `switching`: 2, `ui`: 6, `research`: 6). Cook 700 to 1,000+ verified episodes targeting those thin families and the top P3 failure classes, then train 2-epoch `r=16` and `r=32` candidates. At 2.73 CU/hr on an L4, a 1,000-episode 2-epoch run costs roughly 20 to 30 CU.
2. **Run a batched off-policy GRPO or ReST-EM pass on the frozen base + FP16 LoRA (only if P3 gates justify it).** Keep rollouts free on the laptop `llama-server` and replay judge on Debian, and only spin up Colab once a full scored rollout batch is ready so the GPU never sits idle waiting on the 3070.
3. **Run multi-epoch, higher-rank, and multi-seed sweeps while VMs are warm.** Since `c2_r16_ep1` beat `c1_r8_ep1` (val 0.7448 vs 0.7502) and was still improving late in epoch 1, test 2-epoch `r=16`, `r=32`, and 2-seed repeats on the winning config (~4 to 8 CU per L4 run) to verify gains are real and not single-seed noise.

### RL and Backup Guardrails (added 2026-12-14)

Two technical traps to avoid before running any RL pass, plus two operational rules:

- **Offline-batched GRPO only (no live GPU wait loop):** Generating 4 to 8 multi-turn rollouts per task on the laptop 3070 is slow in wall-clock time. Never keep a Colab GPU (especially an A100) running while waiting for laptop rollouts. Generate, score, and save the full batch locally first, then boot Colab strictly for the gradient pass, export, and stop. Document this honestly as **iterated off-policy GRPO**, not textbook on-policy GRPO.
- **GGUF-vs-NF4 policy mismatch and loss masking:** Rollouts come from the PTQ1_0 ternary GGUF in `llama.cpp`, while GRPO gradients run on the NF4-unpacked PyTorch model. Greedy string parity at scale 0 does not guarantee matching token-level logprobs. Before trusting GRPO importance ratios, measure token-level logprob divergence between `llama-server` and the NF4 model on rollout tokens, clip ratios conservatively, and mask all user and tool-output tokens out of the loss. If logprob divergence is noisy, use ReST-EM (rejection-sampled SFT on filtered winners), which has no importance ratios.
- **Stop on gates, not on zero CU:** Units roll over for 90 days. Spend CU only when P3 results and the failure taxonomy justify the next experiment; stopping early on a pre-registered gate is stronger than padding runs to burn the quota. Always verify live balance and GPU burn rates with `colab usage` before starting an A100 session.
- **Automatic backups:** Write checkpoints, adapters, and logs directly to Google Drive during Colab runs rather than relying on manual `colab download` before VM teardown. Commit `RESULTS.md`, `EVAL.md`, and any raw RL rollouts/rewards to git or HF so results stay reproducible.

### Stage B: Iterated Off-Policy GRPO Feasibility & Pilot Workflow (added 2026-12-14)

- **Goal:** Starting from the SFT winner `c5_v2_r8_ep1_s1337` (`runs/p2/c5_v2_r8_ep1_s1337/`, `r=8`, scale `0.50`, 91.3% CRUD exec, 65.2% exact args, 34 calls, 0 timeouts), test whether verifiable RL can cut redundant CRUD tool calls toward Gate C (-20%, <=27 calls) and lift exact-arg accuracy past 15/23 without regressing `eval_ajax_basic_tools` (10/10) or `eval_odysseus_tool_use` (14/20 quality, 0 repetitive calls).
- **Constraints:** Live balance is ~163 CU (verify first with `colab usage`). Spend CU strictly on Colab gradient steps; never hold a Colab GPU open while waiting on laptop rollouts. Keep `c5` untouched as the shipped fallback. Stop if a gate fails rather than burning remaining CU.
- **Layout:** Keep all RL scripts and rollout batches under `/home/josh/hillclimb/work/rl/` and `/home/josh/hillclimb/runs/rl/`. Reuse `/home/josh/hillclimb/work/p3/run_p3_eval.py` for evaluation and `/home/josh/hillclimb/odysseus` untouched over HTTP (`http://127.0.0.1:7011`).
- **Tasks (in strict order, stop at Gate 1 if noisy):**
  1. **Local rollout sample & variance check (0 CU):** Load `c5_v2_r8_ep1_s1337` @ `0.50` on the laptop `llama-server` (`--reasoning-effort medium`, `temperature=0.65`, `n_probs`/logprobs enabled). Generate 4 to 8 rollouts each on ~10–15 multi-turn CRUD/tool tasks drawn from the training split (never held-out eval/test tasks). Score deterministically on Debian (pass/fail + exact args + penalty for extra tool calls, timeouts, invented IDs, think leaks). Confirm real within-group reward variance before spending any CU.
  2. **GGUF-vs-NF4 logprob parity gate (~2–4 CU on Colab L4):** Upload those ~10 scored rollout traces to Colab and compute assistant-token logprobs under the NF4-unpacked base + `c5` adapter (at scale `0.5` or `1.0`). Compare token-level logprobs against the `llama-server` PTQ1_0 rollout logprobs. Record mean/p95 absolute logprob difference and KL divergence.
     - If logprobs align cleanly, proceed to Step 3 (iterated off-policy GRPO).
     - If logprobs diverge significantly, do **not** run GRPO; report the measurement and pivot to **ReST-EM** (filter laptop rollouts to strict 1-call exact-arg winners and run a light `lr=5e-6`, `r=8` SFT update).
  3. **Batched GRPO pilot (1 iteration, ~15–30 CU on Colab A100 40/80 GB or L4 if VRAM fits):** Generate and save a full scored batch locally first (40–60 tasks x 4–8 rollouts), mount Google Drive for automatic checkpointing, then boot Colab strictly for the gradient pass. Use `r=8`, low `lr` (`2e-6` to `5e-6`), tight KL penalty (`beta`) via `model.disable_adapter()` for reference logprobs, conservative ratio clipping, and strict masking of all system/user/tool-output tokens out of the loss. Export f16 GGUF, save to Drive + Debian, and stop Colab immediately.
  4. **Offline P3 eval & honest report (0 CU):** Run `run_p3_eval.py` across `0.35 / 0.50 / 0.65` on `ajax`, `tool_use`, and `crud` (same laptop flags, greedy decoding). Append results (including negative results) to `RESULTS.md` without overwriting existing sections, and report back before starting a second iteration.
- **Pitfalls:**
  - `c3_v2_r16_ep2` proved the ternary base over-steers easily; never use high LR, 2+ SFT epochs, or drop KL regularization.
  - Always call `POST /api/chat/stop/{session_id}` on turn timeout and wait for `llama-server` `/slots` idle during local rollouts to prevent queue pileups.
  - Never include `eval_odysseus_crud.py` or held-out test tasks in rollout training prompts.
  - When updating `RESULTS.md`, append only; never overwrite Section 6 (Eval and Harness Limitations).

## 9. Unknowns the first session resolves

- Actual CU/h for the card actually assigned, and whether A100 80 GB is offered at all on AI Pro.
- Real tokens/s for 27B NF4 LoRA at 4k, which sets the true per-candidate cost.
- Whether the ~147 GB volume holds the unpacked base plus two checkpoints without pruning.
- Whether `colab download` of a 40-90 MB adapter is reliable enough for the offline eval loop.

## 10. For the next agent, start here

1. Confirm the entitlement is still 200/month and check the account balance panel; do not trust
   this file's numbers after a quarter, Google changes them.
2. Do the offline work in PLAN.md P0 and P1 first. It costs no units and gates everything.
3. Then Session 0 for the 10-15 min smoke check (plus `colab usage`). Update §3 with the real tok/s number the same day.
4. Never spend units on anything in §7.