# Upgrades Cheatsheet (Wave 1 & Wave 2)

Plain-English guide to only the **newly added** algorithms and SQL patterns in this upgrade, with exact file references and 2-sentence interview soundbites.

---

### 1. Reciprocal Rank Fusion (RRF) — Hybrid Vector + Keyword Search
- **Where:** `app/agents/policy_rag.py` → `compute_rrf_score()`, `retrieve_policies_node()` (SQL CTE with `vec_hits` + `fts_hits`)
- **What it does:** Runs both semantic vector search (`pgvector` `<=>`) and PostgreSQL full-text keyword search (`ts_rank` on a `GENERATED` `search_tsv` column), then merges their ranks with `1 / (60 + rank_vec) + 1 / (60 + rank_fts)`. Documents that rank well in *both* systems float to the top without needing fragile score normalization across cosine similarity vs. BM25/ts_rank scales.
- **Interview soundbite:** "Pure vector search misses exact policy IDs or acronyms, while keyword search misses paraphrases. We combine both in a single PostgreSQL CTE using Reciprocal Rank Fusion (`k=60`) because rank-based fusion avoids tuning incomparable similarity scales."

### 2. Indian GSTIN Mod-36 Check Digit
- **Where:** `app/agents/tax_compliance.py` → `compute_gstin_check_digit()`, `validate_gstin()`, `check_gst_compliance()`
- **What it does:** Maps `0-9A-Z` to `0..35`, multiplies the first 14 characters by alternating weights `1, 2`, sums `q + r` from `divmod(val * weight, 36)`, and verifies character 15 equals `(36 - sum % 36) % 36`. Also enforces intra-state (`CGST + SGST`) vs. inter-state (`IGST`) rules using the 2-digit GST state prefix.
- **Interview soundbite:** "Regex alone catches bad lengths, not typos or fabricated GSTINs. We validate the official Mod-36 check digit and intra/inter-state tax split deterministically in Python so invalid vendor tax IDs are always routed to human review without crashing LLM extraction."

### 3. `pgvector` HNSW Index (`vector_cosine_ops`)
- **Where:** `app/db/postgres.py` → `init_db()` (`idx_processed_invoices_embedding_hnsw`, `idx_policy_documents_embedding_hnsw`)
- **What it does:** Builds a Hierarchical Navigable Small World graph index over 768-dim embeddings so cosine-distance (`<=>`) nearest-neighbor queries run in logarithmic approximate time instead of full sequential table scans. Pairing it with `ORDER BY embedding <=> %s::vector` (ascending distance, not `1 - (...) DESC`) lets PostgreSQL actually use the index.
- **Interview soundbite:** "Without an index, `pgvector` does an O(N) brute-force scan over every historical invoice. We added HNSW indexes with `vector_cosine_ops` and order directly by ascending `<=>` distance so Postgres uses the index scan for sub-millisecond vector lookup as history grows."

### 4. SQL Rolling 72-Hour Window (Split-Invoice "Smurfing")
- **Where:** `app/agents/fraud_signals.py` → `evaluate_fraud_signals()`, `detect_split_invoice()`
- **What it does:** Sums `grand_total` of recent `processed_invoices` for the same vendor within `±3 days` of `invoice_date` (or last 72 hours of `created_at`) plus the incoming bill. Flags threshold evasion when an individual invoice is `<= ₹50,000` (looks innocent alone) yet the rolling total crosses `> ₹50,000` across 2+ bills.
- **Interview soundbite:** "Vendors can bypass a ₹50k auto-approval gate by splitting one ₹70k bill into two ₹35k invoices. We detect smurfing using a rolling 72-hour SQL window per vendor and force human review whenever the combined total breaches the threshold."

### 5. Idempotency Keys & Replay-Safe MCP Ledger
- **Where:** `app/mcp_server/client.py` → `call_mcp_tool_idempotent()`, `app/db/postgres.py` (`mcp_action_ledger`, `invoice_submissions`)
- **What it does:** Stores `content_hash` (SHA-256) in `invoice_submissions` so duplicate uploads return the existing `thread_id` (`deduplicated: true`) unless `?force=true`. For side effects, `finalize_node` checks `mcp_action_ledger` by `f"{thread_id}:{tool_name}"` before spawning the MCP subprocess, returning the cached result if already executed.
- **Interview soundbite:** "In financial workflows, retrying a timed-out HTTP request must never double-pay a vendor. We enforce idempotency at two boundaries: SHA-256 submission deduplication at the API edge and a Postgres `mcp_action_ledger` keyed by `thread_id:tool_name` before executing any MCP action."

### 6. Server-Sent Events (SSE) vs. WebSockets
- **Where:** `app/main.py` → `start_triage_stream()`, `start_triage_file_stream()`, `_stream_graph_sse()`; `static/index.html` → `consumeSSE()`
- **What it does:** Streams `event: node` updates (node name, `elapsed_ms`, status delta) from `graph.stream(..., stream_mode="updates")` over a standard HTTP response (`text/event-stream`). Consumed via `fetch()` + `ReadableStream` so the dashboard lights up each node live without a separate WebSocket protocol or frontend build step.
- **Interview soundbite:** "Progress streaming during invoice triage is strictly one-way from server to browser, so SSE gives us real-time node updates over plain HTTP without WebSocket handshake complexity. Because it runs as a sync generator in Starlette's threadpool, it also avoids colliding with `asyncio.run()` inside our stdio MCP client."

### 7. LangGraph `get_state_history()` (Time-Travel Checkpoint Inspector)
- **Where:** `app/main.py` → `get_triage_history()` (`GET /invoices/{thread_id}/history`)
- **What it does:** Walks every persisted PostgreSQL checkpoint for a `thread_id` in chronological order, computing `changed_keys`, `next_nodes`, `status`, and `audit_trail_length` at each superstep. Gives auditors complete forensic visibility into why and when an invoice paused, retried, or changed state.
- **Interview soundbite:** "Every LangGraph superstep commits a snapshot to `PostgresSaver`, so `get_state_history()` gives us built-in time-travel auditing for free. Our `/history` endpoint diffs consecutive snapshots so compliance teams can inspect exact state changes across retries, parallel branches, and human sign-offs."
