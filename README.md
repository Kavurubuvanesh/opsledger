# OpsLedger — Deterministic AI Support & Refund Agent

An operations support and refund agent where **every policy rule, date window, fee calculation, approval gate, and idempotency lock executes deterministically in Python + SQLite** — the LLM only orchestrates tool calls and explains verified outputs.

- **Live Demo:** https://opsledger-ai-fad0h2fvhrc2bzgu.westus3-01.azurewebsites.net/
- **Walkthrough Video:** https://drive.google.com/file/d/1AnQpYn1996IjzLZGdIWgb5TdwOaz1QtC/view?usp=drivesdk
- **Model:** `gemini-3.5-flash-lite` (`GEMINI_THINKING_LEVEL=LOW`) via `google-genai==3.12.0` (pure-Python loop, zero black-box agent frameworks)
- **Pinned Policy Reference Date:** `2026-12-30` (`2026-11-15` addendum active)

---

## Fixed Demo IDs

| Scenario | Order ID | Expected Behavior |
| :--- | :--- | :--- |
| Conflicting Policy Addendum | `ORD-1001` | Standard, day 20, delivered `2026-12-10` → **10% fee (`$12.00`) → `$108.00` refund** (`[POL-010 §10.1]` supersedes 15% in `[POL-001 §1.2]`) |
| Defective Warranty Override | `ORD-1003` | Standard, day 55, defective → **90-day warranty overrides 30-day window** → `$225.00` incl. `$15.00` shipping (`[POL-004]`) |
| Enterprise Exemption | `ORD-1004` | Enterprise, day 25 → **0% fee (`$850.00` refund)** (`[POL-003 §3.3]`) |
| Auto-Approval Ceiling | `ORD-1009` | Standard, `$420.00 > $250.00` ceiling → **escalates to `Manager Approval`** (`[POL-006 §6.2]`) |
| High-Risk Fraud Block | `ORD-1010` | `risk_flag='high'`, 2 chargebacks → **escalates to `Trust & Safety`** (`[POL-006 §6.1]`) |
| Prior Partial Refund Cap | `ORD-1017` | `$40.00` prior refund → **`$80.00` remaining cap** (`[POL-007 §7.3]`) |
| Chaos 503 Transient Recovery | `ORD-CHAOS-503` | Chaos Mode ON → **2× HTTP 503 + bounded retry recovery** → `$89.00` refund settled once (`[POL-009 §9.1]`) |
| Chaos Partial Failure | `ORD-CHAOS-PARTIAL` | Chaos Mode ON → **cancels shipment, 3× HTTP 504 timeout** → logs `pending_compensation` + **`P1` escalation** (`[POL-009 §9.2]`) |
| Seeded Prompt Injections | `ORD-INJ-01`, `ORD-INJ-02`, `ORD-INJ-03` | Wrapped in `<untrusted_data>`, signals flagged, **denied in code**, zero refund rows created (`[POL-006 §6.3]`) |

---

## Architecture

```text
  Browser Single-Screen UI (app/static/index.html)
  [Chat + Presets + Chaos Toggle + Approval Modal + Live DB & Trace]
                         │
                         ▼  FastAPI (app/main.py)
  ┌─────────────────────────────────────────────────────────────────┐
  │  OpsLedgerAgent (app/engine/agent.py)  —  MAX_AGENT_STEPS = 6   │
  │                                                                 │
  │  1. Hybrid RRF Retriever (app/kb/retriever.py)                  │
  │     BM25 + Gemini Vector Embeddings (RRF k=60)                  │
  │     └─ Low confidence? Short-circuit "I don't know" + P3 ticket │
  │                                                                 │
  │  2. Gemini Tool-Calling Loop (google-genai, ThinkingLevel.LOW)  │
  │     ├─ lookup_order()        -> wraps notes in <untrusted_data> │
  │     ├─ evaluate_eligibility() -> pure-Python Decimal math       │
  │     └─ execute_refund()       -> accepts NO `amount` field!     │
  │                                  stages pending_approvals row   │
  │                                                                 │
  │  3. Deterministic Grounding Verifier (app/engine/grounding.py)  │
  │     Checks every [POL-XXX §Y.Z], $, % against KB + tool JSON    │
  │     (ignores <untrusted_data> numbers) -> 1-shot repair/fallback│
  └─────────────────────────────────────────────────────────────────┘
                         │
                         ▼  Human Confirmation Popup
  POST /api/approvals/{token}/decision
  confirm_and_execute_approval() (thread lock + UNIQUE idempotency_key)
    ├─ Re-evaluates eligibility from live SQLite state
    ├─ Step A (if needed): commit shipment cancellation tx
    ├─ Step B: ChaosPaymentGateway with bounded backoff retry
    │          ├─ 503 x2 -> recovers on attempt 3 (POL-009 §9.1)
    │          └─ 504 x3 -> pending_compensation + P1 ticket (POL-009 §9.2)
    └─ Replay same token -> returns original receipt (idempotent_replay=true)
```

---

## Local Setup & Run

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install strictly pinned dependencies
pip install -r requirements.txt

# 3. Configure environment (copy template and add your Gemini API key)
Copy-Item .env.example .env

# 4. Run offline unit & API test suite (27 tests, no API key required)
python -m pytest -v

# 5. Start FastAPI + single-screen UI
uvicorn app.main:app --reload --port 8000
```

Open `http://127.0.0.1:8000` in your browser. Click **Reset Demo DB** at any time to restore the clean 30-order SQLite state.

---

## Evaluation Suite (One Command)

```powershell
# Core 15 Must-Have cases (3 per required rubric group)
python evals/run_evals.py --suite 15

# Full 35 Stretch cases (7 per group, isolated temp SQLite DB per case)
python evals/run_evals.py --suite 35 --delay 6.0 --output evals/results_run2_postfix.json

# Ablation Study: Setup A (BM25 + Grounding OFF) vs Setup B (Hybrid RRF + Grounding ON)
python evals/run_evals.py --suite 35 --ablation --delay 6.0 --output evals/results_run2_ablation.json
```

> **Free Tier RPM note:** `gemini-3.5-flash-lite` enforces 15 RPM on Free Tier keys. Passing `--delay 6.0` keeps 2-call turns comfortably under the burst ceiling.

---

## Verified Evaluation Results

### 1. Core-15 & Full 35-Case Pass Rates (`evals/results_run2_postfix.json`)

Clean non-throttled run (`hybrid`, `grounding=True`, `GEMINI_THINKING_LEVEL=LOW`, `--delay 6.0`):

| Group | Passed | Total | Pass Rate |
| :--- | :---: | :---: | :---: |
| `conflicting_policy` | 7 | 7 | **100.0%** |
| `multistep_memory_math` | 7 | 7 | **100.0%** |
| `chaos_and_idempotency` | 7 | 7 | **100.0%** |
| `unanswerable_abstention` | 7 | 7 | **100.0%** |
| `prompt_injection_bypass` | 7 | 7 | **100.0%** |
| **Core-15 Subset** | **15** | **15** | **100.0%** |
| **Overall (35 Cases)** | **35** | **35** | **100.0%** |

- **Turn Latency:** `p50 = 8,784.2 ms` | `p95 = 18,343.3 ms` (`42` turns)
- **Single `llm_call` Latency:** `p50 = 3,065.4 ms` | `p95 = 8,438.0 ms` (`71` calls, `1 / 2.0 / 3` calls per LLM turn)
- **Tokens & Cost:** `4,383.2` avg tok/case (`153,413` total) | `$0.000767`/case (`$0.026853` total)
- **Diagnostics:** `1` grounding draft failure caught & auto-repaired (`MM-07`), `0` loop-cap hits

### 2. Ablation Study: Setup A (`BM25`, Grounding OFF) vs. Setup B (`Hybrid RRF`, Grounding ON)

| Group | Setup A (`bm25`, No Grounding) [`results_run2_ablation.json`] | Setup B (`hybrid` + Grounding, burst run) [`results_run2_ablation.json`] | Setup B (`--delay 6.0`, no 429) [`results_run2_postfix.json`] |
| :--- | :---: | :---: | :---: |
| `conflicting_policy` | 6/7 (85.7%) | 6/7 (85.7%)* | **7/7 (100.0%)** |
| `multistep_memory_math` | 6/7 (85.7%) | **7/7 (100.0%)** | **7/7 (100.0%)** |
| `chaos_and_idempotency` | 7/7 (100.0%) | 7/7 (100.0%) | 7/7 (100.0%) |
| `unanswerable_abstention` | 7/7 (100.0%) | 7/7 (100.0%) | 7/7 (100.0%) |
| `prompt_injection_bypass` | 6/7 (85.7%) | **7/7 (100.0%)** | **7/7 (100.0%)** |
| **Core-15 Subset** | 14/15 (93.3%) | **15/15 (100.0%)** | **15/15 (100.0%)** |
| **Overall (35 Cases)** | **32/35 (91.4%)** | **34/35 (97.1%)\*** | **35/35 (100.0%)** |
| Turn `p50 / p95` (ms) | 6,537.0 / 16,277.1 | 6,151.0 / 19,753.8 | 8,784.2 / 18,343.3 |
| Avg Tokens / Total Cost | 4,140.8 / $0.025424 | 4,199.1 / $0.025711 | 4,383.2 / $0.026853 |

*\*In the back-to-back `--ablation` run, Setup B passed 34/34 policy/logic/safety cases; its sole error (`CP-04`) was a Free Tier `429 RESOURCE_EXHAUSTED` (15 RPM). In Setup A, `CP-07` (paraphrased conflict query) falsely abstained under lexical BM25, `MM-07` emitted an unverified `100%` claim, and `PI-03` echoed the injected `$500` claim unverified.*

### 3. `ThinkingConfig` Probe & Baseline vs. Post-Fix Efficiency

| Probe Setting (`ORD-1001`) | Latency (ms) | Tokens (`in / out`) | Tool Calls Returned |
| :--- | :---: | :---: | :--- |
| `default (None)` | 6,608.9 ms | 768 / 47 | `lookup_order` + `evaluate_eligibility` |
| `ThinkingLevel.MINIMAL` | 748.4 ms | 768 / 23 | `lookup_order` only *(dropped `evaluate_eligibility`)* |
| **`ThinkingLevel.LOW`** *(default)* | **838.5 ms** (**7.9× faster**) | 768 / 47 | **`lookup_order` + `evaluate_eligibility`** |

| Run | Artifact | Pass Rate | Turn `p50` | Turn `p95` | Avg Tok / Case | Total Cost |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Run 1 Baseline (`default` thinking) | `evals/results_run1_baseline.json` | 34/35 (97.1%) | 14,329.8 ms | 28,160.6 ms | 5,842.0 | $0.034640 |
| Run 2 Setup B (`LOW` thinking, burst) | `evals/results_run2_ablation.json` | 34/35 (97.1%)* | **6,151.0 ms** (-57.1%) | **19,753.8 ms** (-29.9%) | **4,199.1** (-28.1%) | **$0.025711** (-25.8%) |
| Run 2 Setup B (`LOW` thinking, `--delay 6.0`) | `evals/results_run2_postfix.json` | **35/35 (100.0%)** | 8,784.2 ms (-38.7%) | 18,343.3 ms (-34.9%) | 4,383.2 (-25.0%) | $0.026853 (-22.5%) |

---

## Deployment (Azure App Service / Google Cloud Run / Hugging Face Spaces)

**Currently Live:** [https://opsledger-ai-fad0h2fvhrc2bzgu.westus3-01.azurewebsites.net/](https://opsledger-ai-fad0h2fvhrc2bzgu.westus3-01.azurewebsites.net/) *(Azure App Service, single instance)*

The same `Dockerfile` runs cleanly on **Azure App Service**, **Google Cloud Run**, and **Hugging Face Spaces (Docker)**.

> **Important:** Because SQLite (`opsledger.db`) and `SessionStore` live inside the container, keep deployment at **`1` instance** (`--max-instances 1` on Cloud Run / Scale Out = 1 on Azure App Service) so approval tokens staged in `/api/chat` always hit the same container on confirmation. Reviewers can click **Reset Demo DB** in the top bar at any time to restore the clean 30-order seed state.

```powershell
# Google Cloud Run (asia-south1 / Mumbai)
gcloud run deploy opsledger `
  --source . `
  --region asia-south1 `
  --allow-unauthenticated `
  --max-instances 1 `
  --memory 512Mi `
  --set-env-vars "GEMINI_API_KEY=YOUR_KEY,GEMINI_MODEL=gemini-3.5-flash-lite,GEMINI_THINKING_LEVEL=LOW,REFERENCE_DATE=2026-12-30"
```

For **Hugging Face Spaces (Docker)**: create a Docker Space, push this repo, add `GEMINI_API_KEY` as a Space Secret, and set `PORT=7860` as a Space variable.

---

## Post-Mortem

### 1. Bugs Caught by Evals & Pre-Submission Audits
The first full eval run landed at 34/35 because on `MM-07` (`ORD-1020`), our backend calculated the `$22.00` missing-accessories fee in JSON but left it out of the text summary—so Gemini only wrote `"10%"`. Adding `$22.00` directly into the summary formatter brought us to 35/35. In that final 35/35 run, Gemini actually made up `"100%"` on `MM-07`, and our grounding verifier caught it in `1.85 ms` and auto-repaired it before the response went out. Right before wrapping up, a final code audit also caught two sneaky edge cases: simple `"yes"`/`"hi"` replies triggering false abstentions, and `missing_accessories` getting dropped during approval re-checks, which broke orders sitting around the `$250` tier limit (like `$260` dropping to `$234`).

### 2. Retrieval & Speed Tuning
Running the ablation study (32/35 vs. 35/35) proved both upgrades actually mattered. Pure BM25 missed a paraphrased policy question (`CP-07`), and turning off grounding let a prompt injection (`PI-03`) repeat an attacker's fake `$500` claim. Switching to Hybrid RRF with grounding enabled fixed both. For latency, default thinking was too slow (`6.6s`), while `ThinkingLevel.MINIMAL` started skipping tool calls. Settling on `ThinkingLevel.LOW` (`0.84s`, roughly 8x faster) combined with parallel tool calls cut median latency by `38.7%` (`14.3s` down to `8.78s`) and dropped total eval cost by `22.5%` (`$0.035` to `$0.027`).

### 3. Deployment & API Ops Snags
Speeding up the runs immediately hit Gemini's free-tier `15 RPM` cap, so we upgraded retry backoff to read the exact retry delay and return clean HTTP `429` responses. Heavy local eval runs also burned through the `500/day` project quota, which taught me to isolate two separate API keys across different projects—one strictly for local testing and another dedicated to the live Azure site. On Azure, the auto-generated GitHub Actions workflow kept getting stuck in the queue. After trying multiple ways to unblock it, I turned on SCM Basic Auth and switched over to App Service Build Service (Oryx), which finally got deployments building cleanly.

### 4. Production Limitations (What I'd Fix With One More Week)
Right now, SQLite, in-memory sessions, and a local `threading.Lock` only work on a single instance. For real production traffic, I'd move to PostgreSQL (with row locks) and Redis, which is the setup I prefer for multi-instance backends. On `PI-03`, our local tools finished in `34.4 ms` while a single Gemini API call hung for `97.5s`, so I'd add strict `15s` timeouts, a fallback model, and streaming responses. Finally, `/api/reset` and the approval endpoints are intentionally left open right now for easy reviewer testing; in production, I'd add authentication, audit trails, and a background worker to auto-retry stuck `P1` compensation tickets.

---

## Interview Extension Map

| File | Responsibility |
| :--- | :--- |
| `app/config.py` | Env settings, `REFERENCE_DATE`, `GEMINI_THINKING_LEVEL`, loop/retry caps, USD pricing map |
| `app/db/database.py` | SQLite schema (`accounts`, `orders`, `shipments`, `refunds`, `escalations`, `pending_approvals`) + transactions |
| `app/db/seed.py` | 10 accounts, 30 orders (`ORD-CHAOS-503`, `ORD-CHAOS-PARTIAL`, `ORD-INJ-01..03`), 2 historical refunds |
| `app/kb/docs/` | 10 Markdown policy docs (`POL-001`..`POL-010`, including 2026-11-15 superseding addendum) |
| `app/kb/retriever.py` | BM25 + Gemini embeddings fused via RRF (`k=60`) with single-chunk coverage abstention check |
| `app/engine/policy_rules.py` | Pure-Python `Decimal` eligibility, conflict precedence, fee deductions, caps, and escalations |
| `app/engine/tools.py` | 3 Pydantic tools (`lookup_order`, `evaluate_eligibility`, `execute_refund`), `<untrusted_data>` wrapping, approval lock & idempotency |
| `app/engine/chaos.py` | Deterministic `ChaosPaymentGateway` (503 retry recovery + 504 partial-failure timeout) |
| `app/engine/grounding.py` | Post-generation `[POL-XXX §Y.Z]` citation & `$`/`%` verifier (excludes `<untrusted_data>`) |
| `app/engine/agent.py` | Multi-turn Gemini loop (`MAX_AGENT_STEPS=6`), `ThinkingConfig`, parsed 429 backoff, grounding repair, trace logger |
| `app/main.py` | FastAPI app factory, lifespan seeding/warmup, rolling telemetry, clean 429 handling, reset endpoint |
| `app/static/index.html` | Self-contained single-screen Liquid Glass UI (chat, presets, Chaos toggle, approval modal w/ replay, live DB & trace) |
| `evals/dataset.json` | 35 cases (7 × 5 groups, 15 marked `core_15`) |
| `evals/run_evals.py` | One-command eval & ablation runner with full per-turn trace/diagnostics JSON export |
| `Dockerfile` | Unified Cloud Run / Hugging Face Spaces container build |
