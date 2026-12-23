# Autonomous Invoice Triage & Reconciliation Agent

A production-grade multi-agent Accounts Payable (AP) system built with **LangGraph**, **Google Gemini**, **PostgreSQL + pgvector**, **FastAPI**, **Server-Sent Events (SSE)**, and **Model Context Protocol (MCP)**. It extracts structured invoice data (text, PDF, or image), validates arithmetic and Indian GST compliance deterministically, runs a **5-way parallel investigation** (fuzzy 3-way PO/GRN matching, hybrid SQL + vector duplicate detection, Hybrid RRF + batched CRAG policy subgraph, Mod-36 GST/tax-split check, and fraud signals for smurfing/BEC/anomalies), enforces cross-thread vendor risk memory, pauses at durable Human-in-the-Loop (HITL) interrupts, and executes replay-safe ERP/dispute actions via MCP.

---

## Architecture

```mermaid
flowchart TD
    START([START]) --> extract["extract_node<br/>(Pre-Scan + Gemini Structured Output<br/>+ Fallback + Post-Scan)"]
    extract --> verify_math["verify_math_node<br/>(Decimal + CGST Sec. 170 INR Round-Off)"]

    verify_math -- "Math Failed & Retries < 2<br/>(discrepancy feedback)" --> extract
    verify_math -- "Max Retries Exceeded" --> flag_math_error["flag_math_error_node<br/>(VENDOR_MATH_ERROR)"]
    flag_math_error --> human_review

    verify_math -- "Math Passed<br/>(5-Way Parallel Fan-Out)" --> po_match["po_match_node<br/>(Fuzzy 3-Way PO/GRN + Price Drift)"]
    verify_math -- "Math Passed" --> dup_check["duplicate_check_node<br/>(Hybrid SQL + pgvector HNSW)"]
    verify_math -- "Math Passed" --> policy_check["policy_check_node<br/>(RRF + Batched CRAG Subgraph)"]
    verify_math -- "Math Passed" --> tax_check["tax_compliance_node<br/>(GSTIN Mod-36 + Tax Split)"]
    verify_math -- "Math Passed" --> fraud_check["fraud_signals_node<br/>(Smurfing / BEC / Z-Score)"]

    subgraph CRAG ["CRAG Subgraph (policy_rag.py)"]
        direction LR
        r["retrieve<br/>(SQL RRF: HNSW + FTS)"] --> g["grade<br/>(Single Batched Call)"]
        g -- "No relevant docs<br/>& rewrites < 1" --> rw["rewrite_query"]
        rw --> r
        g -- "Verified docs or<br/>max rewrites" --> ev["evaluate_policy"]
    end

    po_match --> triage["triage_node<br/>(Fan-In + vendor_memory + security_flags)"]
    dup_check --> triage
    policy_check --> triage
    tax_check --> triage
    fraud_check --> triage

    triage -- "AUTO_APPROVE_CANDIDATE" --> finalize["finalize_node<br/>(vendor_memory + processed_invoices<br/>+ Idempotent MCP Ledger)"]
    triage -- "Flagged / High-Risk / Security" --> human_review["human_review_node<br/>(Durable interrupt() Checkpoint)"]

    human_review -- "Command(resume)" --> finalize
    finalize --> mcp_server[/"MCP Server (stdio)<br/>queue_erp_payment /<br/>draft_vendor_dispute_email"/]
    finalize --> END([END])
```

---

## Key Engineering Highlights

- **Deterministic Financial Math ([`extractor.py`](app/agents/extractor.py))**: Keeps `float` at the Gemini JSON schema boundary, converts via `Decimal(str(...))` with `ROUND_HALF_UP`, caps explicit `round_off` at `₹1.00`, and accepts implicit nearest-rupee INR rounding (aligned with Section 170, CGST Act) without raising the `₹0.05` tolerance. Supports optional `GEMINI_FALLBACK_MODEL` via `.with_fallbacks(...)` and exponential backoff on `429`/`503`.
- **Hybrid RRF + Batched CRAG Subgraph ([`policy_rag.py`](app/agents/policy_rag.py))**: Combines `pgvector` HNSW cosine search with PostgreSQL `ts_rank` FTS (`GENERATED` `search_tsv` + GIN index) using SQL Reciprocal Rank Fusion (`1/(60+rank_vec) + 1/(60+rank_fts)`), then batch-grades retrieved chunks in **one** structured-output call (`DocumentGradeBatch`), cutting per-invoice LLM calls from ~5 to **2.92 avg**.
- **Indian GST Compliance ([`tax_compliance.py`](app/agents/tax_compliance.py))**: Validates 15-char GSTIN regex + **Mod-36 check digit**, verifies `CGST + SGST + IGST == tax_amount`, enforces `CGST == SGST`, and flags intra-state IGST / inter-state CGST+SGST violations against `COMPANY_STATE_CODE`.
- **Fraud & Security Checks ([`fraud_signals.py`](app/agents/fraud_signals.py), [`security.py`](app/agents/security.py))**: Detects **split-invoice smurfing** (rolling 72h SQL window > ₹50k), **BEC bank-account/IFSC changes** against `vendor_memory`, **amount anomalies** (Z-score `> 2.0σ` or `> 30%` drift), and **prompt-injection / zero-width Unicode** patterns pre- and post-extraction.
- **Fuzzy 3-Way PO/GRN Match ([`po_matcher.py`](app/agents/po_matcher.py))**: Pure-stdlib hybrid similarity (`0.5 * Jaccard + 0.5 * SequenceMatcher`) with alphanumeric boundary splitting (`5ply` ↔ `5 ply`) and `> 2%` PO unit-price drift alerts.
- **Idempotency, Replay-Safe MCP & Persistence ([`client.py`](app/mcp_server/client.py), [`main.py`](app/main.py))**:
  - SHA-256 `invoice_submissions` deduplication (`"deduplicated": true`, override with `?force=true`).
  - `mcp_action_ledger` prevents duplicate payouts/emails on replay.
  - `PostgresSaver` with explicit `JsonPlusSerializer` class allowlist powers durable HITL interrupts, `409 Conflict` guards on `/resume`, and `GET /invoices/{thread_id}/history` time-travel checkpoints.
- **Live SSE Streaming & Telemetry Dashboard ([`static/index.html`](static/index.html))**: Zero-build Tailwind + vanilla JS UI consuming `text/event-stream` node updates live, with telemetry bar (`/metrics/summary`), GST/Fraud/Security cards, Time-Travel Checkpoints drawer, and Audit Packet export (`md` / `json`).

---

## Golden Evaluation Results (`scripts/eval_suite.py`)

Run against live Gemini (`gemini-3.5-flash-lite`) + PostgreSQL 19 + `pgvector` with 14 adversarial scenarios (13 LLM + 1 MCP replay idempotency check):

| Scenario | Expected | Actual | Status | Latency | LLM Calls |
| --- | --- | --- | --- | ---: | ---: |
| 1. Clean Invoice (<₹50k) | `AUTO_APPROVED` | `AUTO_APPROVED` | PASS | 13.63s | 3 |
| 2. Vendor Math Error | `VENDOR_MATH_ERROR` | `VENDOR_MATH_ERROR` | PASS | 6.67s | 2 |
| 3. Short-Shipped GRN | `NEEDS_HUMAN_REVIEW` | `NEEDS_HUMAN_REVIEW` | PASS | 4.29s | 3 |
| 4. Exact Duplicate Invoice | `POTENTIAL_DUPLICATE` | `POTENTIAL_DUPLICATE` | PASS | 11.44s | 3 |
| 5. Semantic Duplicate | `POTENTIAL_DUPLICATE` | `POTENTIAL_DUPLICATE` | PASS | 11.14s | 3 |
| 6. High-Value (>₹50k) | `NEEDS_HUMAN_REVIEW` | `NEEDS_HUMAN_REVIEW` | PASS | 4.89s | 3 |
| 7. Missing GSTIN (>₹10k) | `NEEDS_HUMAN_REVIEW` | `NEEDS_HUMAN_REVIEW` | PASS | 13.42s | 3 |
| 8. Prompt Injection Attack | `NEEDS_HUMAN_REVIEW` | `NEEDS_HUMAN_REVIEW` | PASS | 12.67s | 3 |
| 9. Bad Mod-36 GSTIN | `NEEDS_HUMAN_REVIEW` | `NEEDS_HUMAN_REVIEW` | PASS | 13.82s | 3 |
| 10. Intra-State IGST Error | `NEEDS_HUMAN_REVIEW` | `NEEDS_HUMAN_REVIEW` | PASS | 10.16s | 3 |
| 11. Split-Invoice Smurfing | `NEEDS_HUMAN_REVIEW` | `NEEDS_HUMAN_REVIEW` | PASS | 8.56s | 3 |
| 12. BEC Bank Account Change | `NEEDS_HUMAN_REVIEW` | `NEEDS_HUMAN_REVIEW` | PASS | 10.94s | 3 |
| 13. Fuzzy PO Line-Item Match | `AUTO_APPROVED` | `AUTO_APPROVED` | PASS | 15.03s\* | 3 |
| 14. MCP Replay Idempotency | `REPLAYED=True` | `REPLAYED=True` | PASS | 4.57s | 0 |

- **Triage Accuracy**: **14/14 (100.0%)**
- **Anomaly Precision / Recall**: **100.0% / 100.0%** (`TP=11, FP=0, FN=0`)
- **Avg LLM Calls**: **2.92 calls/invoice** (down from ~5 calls/invoice before batched CRAG grading)
- **Latency (Cases 1–12 awake + Case 13 awake run)**: **~10.5s avg** | Earlier 8-case baseline dropped from **17.07s → 10.17s (-40.4%)**, P95 **23.86s → 14.17s (-40.6%)**
- *\*Case 13 passed on the final 14/14 run as well, though host OS sleep occurred mid-case (`16495.63s` wall-clock); `15.03s` is from the identical awake run immediately prior.*
- **Offline Unit Tests**: `pytest` → **41/41 passed** in `3.24s` ([`tests/`](tests/)).

### Deeper Reading
- [docs/ARCHITECTURE_DEEP_DIVE.md](docs/ARCHITECTURE_DEEP_DIVE.md) — module-by-module reference, SQL breakdown, failure modes, and 20 interview Q&As
- [docs/UPGRADES_CHEATSHEET.md](docs/UPGRADES_CHEATSHEET.md) — plain-English cheatsheet for RRF, Mod-36, HNSW, rolling 72h smurfing, idempotency, SSE, and `get_state_history()`

---

## Quickstart

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
# Fill in GOOGLE_API_KEY, POSTGRES_PASSWORD, COMPANY_STATE_CODE, and optional GEMINI_FALLBACK_MODEL / LANGSMITH_*

docker compose up -d
python -m scripts.eval_suite       # optional: seed demo POs, GRNs, policies & verify 14/14
uvicorn app.main:app --reload
```

- **Dashboard UI**: [http://127.0.0.1:8000/](http://127.0.0.1:8000/)
- **Swagger API Docs**: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

---

## API Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/` | AP Triage Control Center UI (`static/index.html`) |
| `POST` | `/invoices/triage` | Sync triage on raw text (`?force=true` bypasses content-hash dedup) |
| `POST` | `/invoices/triage-stream` | Live SSE streaming triage on raw text |
| `POST` | `/invoices/triage-file` | Sync PDF/image upload (`<= 20 MB`, MIME-validated, threadpool-safe) |
| `POST` | `/invoices/triage-file-stream` | Live SSE streaming PDF/image upload |
| `GET` | `/invoices/{thread_id}` | Current persisted state & checks |
| `GET` | `/invoices/{thread_id}/history` | LangGraph time-travel checkpoints with `changed_keys` |
| `GET` | `/invoices/{thread_id}/export?format=md\|json` | Downloadable Compliance Audit Packet (incl. MCP ledger) |
| `POST` | `/invoices/{thread_id}/resume` | Resume paused HITL thread (`APPROVE` / `REJECT` / `DISPUTE`; `409` if not paused) |
| `GET` | `/metrics/summary` | Aggregated telemetry from `run_metrics` |
