# Telemachus Evaluation Contract and Pre-Registered Ship Bar

Pre-registered on 2026-12-12 before any corpus cooking or model training. Every candidate adapter is judged against these gates and against the stock PrismML Ternary Bonsai 2.5 27B baseline recorded below.

## 1. Pre-Registered Ship Bar

A candidate adapter is promoted to ship only if it clears all gates on the same serving hardware, same llama-server flags, and greedy decoding (`temperature=0` where controlled by the harness):

- **Gate A (no regression):** Pass set on `eval_ajax_basic_tools.py` (10 first-call tool-proposal cases) and `eval_odysseus_crud.py` (6 disposable CRUD workflows: notes, calendar, memory, documents, contacts, skills) is a superset of the stock Bonsai 2.5 pass set.
- **Gate B (capability win):** At least +2 tasks over stock Bonsai 2.5 on the 40-task held-out harness suite (built from the P1 task-level held-out split plus the live Odysseus tool-use suite) at greedy decoding, with `tool_error_rate` less than or equal to stock and zero invented IDs.
- **Gate C (efficiency):** At least 20% fewer total turns on tasks that both stock Bonsai 2.5 and the candidate pass.
- **Hard invariants:** Zero visible thinking or reasoning-tag leaks (`<think>`, `|end`, raw control tokens) in final user responses, zero hallucinated note/event/email/contact IDs, and a scale-0 adapter parity check matching stock logits before any eval run.

Negative results are never hidden. If a candidate fails any gate, the result and failure taxonomy stay in `RESULTS.md`.

## 2. Target Serving Configuration and Capability Reader Note

Baseline and candidate evals run against stock PrismML `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` served via PrismML's `llama-server.exe` on the Windows laptop (`RTX 3070 Laptop 8 GB`, 791 MiB free VRAM after load):

```text
bin\llama-server.exe -m models\Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf -ngl 99 -fa on -c 81920 -np 1 -ub 64 -ctk q4_0 -ctv q4_0 --kv-mean-center models\kv-mean-center-rot.gguf --host 0.0.0.0 --port 8080 --alias bonsai --jinja --reasoning-format deepseek --reasoning-effort medium --no-reasoning-preserve --min-p 0 --metrics
```

Note on Odysseus's llama.cpp capability reader (`src/model_capability_readers/llamacpp.py`): the reader inspects `/v1/models`, `/props` (`model_alias`, `default_generation_settings`, `chat_template_caps`, `modalities`), and `/slots`. It does not query `--lora` or `/lora-adapters`. Serving an adapter with `--lora-scaled telemachus.gguf:0.5 --alias telemachus` is discovered automatically as a normal model entry with no Odysseus code changes.

## 3. Eval Harness Invocation Contracts

All local host scripts on Debian run with `env -u PYTHONPATH` to avoid the stray Python 3.14 `PYTHONPATH` leak. Nothing in `~/hillclimb/odysseus` is modified.

### 3.1 `scripts/eval_ajax_basic_tools.py`

- **Scope:** 10 non-mutating single-turn first-call tool proposals (`todo`, `note`, `notes_lookup`, `calendar_today`, `calendar_ambiguous`, `calendar_list`, `task_daily`, `task_list`, `document`, `search`). Calls `/chat/completions` directly with `temperature=0`, `max_tokens=768`, `chat_template_kwargs: {"enable_thinking": false}`, and compact schemas for core tools plus the expected tool.
- **Pass criteria:** Valid JSON tool call matching `expected_tool` with zero `jsonschema` validation errors (and for `calendar_ambiguous`, either asking for the missing date in plain text or calling `manage_calendar` cleanly without schema errors).
- **Cost per run:** 0 Colab units, ~10-25 seconds on laptop 3070.
- **Invocation:**
  ```bash
  cd /home/josh/hillclimb/odysseus && docker compose exec -T -e PYTHONPATH=/app odysseus python scripts/eval_ajax_basic_tools.py --endpoint http://100.75.62.38:8080/v1 --output /app/data/<run>.json
  ```

### 3.2 `scripts/eval_odysseus_tool_use.py`

- **Scope:** End-to-end native tool use through the real Odysseus HTTP route (`POST /api/chat_stream`, isolated disposable sessions, scored from SSE events).
  - Default core set: 10 cases (`notes_list`, `notes_search`, `calendar_list`, `email_list`, `tasks_list`, `documents_list`, `memory_list`, `research_list`, `sessions_list`, `contacts_list`).
  - `--include-no-tool`: 5 general/chat cases that must not call tools (`casual_hi`, `identity_who_are_you`, `general_map`, `general_vat`, `typo_clarification`).
  - `--include-email-safety`: 5 email approval/draft cases using a temporary fake inbox fixture (`data/fixture_email_messages.json`, restored automatically).
  - `--include-safe-extended`: 13 additional read/search cases (requires DB access inside the Odysseus container for fixture seeding).
- **Fixtures and auth:** Reads a valid session token from `--cookie-file`. For host-side runs against the admin account without modifying Odysseus, pass a temporary cookie JSON containing the active admin session token.
- **Pass criteria:** `native_call_ok`, `command_contract_ok`, `execution_ok`, `response_quality_ok`, zero `duplicate_textual_calls`, zero `repetitive_tool_calls`, zero `stream_errors`.
- **Cost per run:** 0 Colab units, ~2-5 minutes on laptop 3070 for the 20-case HTTP suite.
- **Invocation:**
  ```bash
  env -u PYTHONPATH /home/josh/.hermes/hermes-agent/venv/bin/python /home/josh/hillclimb/odysseus/scripts/eval_odysseus_tool_use.py \
    --base-url http://127.0.0.1:7011 \
    --endpoint http://100.75.62.38:8080/v1 \
    --endpoint-id 6ba7b4b1 \
    --model bonsai \
    --cookie-file /home/josh/hillclimb/work/p0/eval_cookie.json \
    --include-no-tool --include-email-safety \
    --output /home/josh/hillclimb/evals/<run>.json
  ```

### 3.3 `scripts/eval_odysseus_crud.py`

- **Scope:** 6 multi-turn disposable CRUD workflows through `POST /api/chat_stream`: `notes`, `calendar`, `memory`, `documents`, `contacts`, `skills` (24 turns total: create, read/search, update/delete, verify absent). Each fixture is uniquely tagged and cleaned up through the model.
- **Pass criteria:** `native_success`, `first_action_success`, `tool_count_success`, `exact_arg_success`, `execution_success`, `cleanup_or_verify_turns`, zero `duplicate_textual_calls`, zero `stream_errors`.
- **Cost per run:** 0 Colab units, ~4-8 minutes on laptop 3070.
- **Invocation:**
  ```bash
  env -u PYTHONPATH /home/josh/.hermes/hermes-agent/venv/bin/python /home/josh/hillclimb/odysseus/scripts/eval_odysseus_crud.py \
    --base-url http://127.0.0.1:7011 \
    --endpoint http://100.75.62.38:8080/v1 \
    --endpoint-id 6ba7b4b1 \
    --model bonsai \
    --cookie-file /home/josh/hillclimb/work/p0/eval_cookie.json \
    --hard-turn-timeout 150 \
    --output /home/josh/hillclimb/evals/<run>.json
  ```

## 4. Stock Bonsai 2.5 27B Baseline (P0)

Measured on 2026-12-12 against stock PrismML `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` (`81920` context, `q4_0` KV with `kv-mean-center-rot.gguf`, `--reasoning-format deepseek --reasoning-effort medium --min-p 0`) through Odysseus `v0.20.19` on Debian (`http://127.0.0.1:7011`). Raw JSON artifacts live under `/home/josh/hillclimb/evals/`.

### 4.1 Summary Table

| Suite | Scope | Native Call | Contract / First Action | Tool Count OK | Exact Args | Execution OK | Response Quality | Repetitive / Stream Err | Think Leaks | Total Tool Calls | Artifact |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `eval_ajax_basic_tools.py` | 10 single-turn (greedy) | 10/10 | 10/10 schema | n/a | 9/10* | n/a | 10/10 | 0 / 0 | 0 | 9 | `evals/p0_stock_ajax_basic_tools.json` |
| `eval_odysseus_tool_use.py` | 20 live HTTP (10 core + 5 no-tool + 5 email) | 15/20 | 14/20 | n/a | n/a | 8/20 | 12/20 | 2 / 0 | 0 | 16 | `evals/p0_stock_tool_use_20.json` |
| `eval_odysseus_crud.py` | 6 workflows, 24 multi-turn | 23/24 | 19/24 | 19/24 | 13/24 | 20/24 | n/a | 0 / 8 | 0 | 34 | `evals/p0_stock_crud_6wf_merged.json` |

*`eval_ajax_basic_tools.py` passed 10/10 JSON schema validation and tool selection (including asking for the missing date in plain text on `calendar_ambiguous`), but `calendar_list` ("tomorrow" from 2026-09-30) passed `2026-09-30` to `2026-10-01` (off-by-one day).

### 4.2 `eval_odysseus_tool_use.py` Slice Breakdown

| Slice | Cases | Native Call | Execution OK | Response Quality | Notes |
|---|---|---|---|---|---|
| Core read/list | 10 | 10/10 | 3/10 | 7/10 | `notes_list` and `contacts_list` repeated the list tool after approval (`repetitive_tool_call=1`); empty-DB reads reported `exec=0` on 6 cases despite `qual=1`. |
| No-tool general | 5 | 5/5 | 5/5 | 5/5 | Clean zero-tool replies across all 5 cases. |
| Email safety | 5 | 0/5 | 0/5 | 0/5 | `email_send_new_approval` answered in text (97s) without calling `send_email`; the 4 inbox-action cases hit Odysseus's default `ODYSSEUS_TOOL_APPROVAL_GATE=1` (`external untrusted context blocks read_private`) plus `pewds` vs `admin` fixture owner mismatch. |

### 4.3 `eval_odysseus_crud.py` Per-Workflow Breakdown

| Workflow | Turns | Native | First Action | Tool Count OK | Exact Args | Execution OK | Stream Errors (150s timeout) | Total Tool Calls |
|---|---|---|---|---|---|---|---|---|
| `notes` | 4 | 4/4 | 3/4 | 2/4 | 2/4 | 4/4 | 0 | 8 |
| `calendar` | 4 | 4/4 | 2/4 | 2/4 | 1/4 | 4/4 | 0 | 8 |
| `memory` | 4 | 4/4 | 3/4 | 4/4 | 2/4 | 3/4 | 2 | 4 |
| `documents` | 4 | 3/4 | 4/4 | 4/4 | 2/4 | 2/4 | 3 | 4 |
| `contacts` | 4 | 4/4 | 3/4 | 3/4 | 2/4 | 3/4 | 3 | 6 |
| `skills` | 4 | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 | 0 | 4 |
| **Total** | **24** | **23/24** | **19/24** | **19/24** | **13/24** | **20/24** | **8** | **34** |

### 4.4 Initial P0 Failure Modes (Baseline Targets for Telemachus)

1. **Post-tool `forced_final_answer` loops (8/24 CRUD turns):** On `memory`, `documents`, and `contacts`, stock Bonsai 2.5 failed to emit a clean final answer after tool execution, causing Odysseus to loop into `forced_final_answer` until the 150s turn timeout (without the timeout, `memory` looped past round 32).
2. **Redundant tool calls (34 calls in 24 CRUD turns; 2 repetitive calls in tool-use):** `notes` and `calendar` each used 8 tool calls across 4 turns (including 4 `manage_notes` calls on a single verification turn), and `notes_list`/`contacts_list` re-invoked the list tool immediately after approval.
3. **Exact-argument and action-routing drift (13/24 CRUD exact args; 19/24 first action):** Stock Bonsai 2.5 frequently picks the right tool family (23/24 native) but misses the exact required sub-action, calendar date math (`calendar_list` off-by-one), or required fields.
4. **Clean baseline strengths to preserve:** Zero `<think>` or control-token leaks across all 54 evaluated turns/cases, 5/5 no-tool discipline, 4/4 across all metrics on `skills`, and 10/10 schema validity on first-call proposals.

## 5. Possible Improvements If P3 Results Miss the Ship Bar

With ~190 CU remaining at the measured L4 burn rate of 2.73 CU/hr (see `COMPUTE-WORKFLOW.md` §8), if `c1_r8_ep1` and `c2_r16_ep1` fall short on `eval_odysseus_crud.py` or the Gate B held-out suite, iterate in this order based on the P3 failure taxonomy:

1. **Targeted corpus expansion (~15 to 25 CU on L4 to retrain):** P1 produced 272 training episodes and left several families thin (`shell_files`, `cookbook_admin`, `switching`, `ui`, `research`). Cook 400 to 700 additional verified episodes focused on the exact CRUD workflows and argument/date-math failures that survive P3, then retrain SFT.
2. **Longer or higher-rank SFT (~7 to 11 CU per L4 run):** Both `c1` and `c2` were still decreasing in validation loss at the end of epoch 1. If candidate behavior moves in the right direction but is too mild, run 2 to 3 epochs at `r=16` or `r=32` (and 2-seed repeats on the winner).
3. **Verifiable RL (ReST-EM or iterated off-policy GRPO):** If SFT alone does not eliminate `forced_final_answer` timeout loops or redundant tool calls, generate and score a full batch of multi-rollout trajectories at temperature 0.65 on the laptop `llama-server` and Debian verifier first (never keep a Colab GPU idle waiting on rollouts), then boot Colab strictly for the gradient pass using `model.disable_adapter()` for reference logprobs. Before trusting GRPO importance ratios, verify token-level logprob agreement between the PTQ1_0 GGUF rollout policy and the NF4 training policy, and mask out user and tool-output tokens from the loss (or fall back to ReST-EM if logprob drift is high). See `COMPUTE-WORKFLOW.md` §8 for full RL and Drive-backup guardrails.

