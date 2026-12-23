import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import time
import uuid
from contextlib import asynccontextmanager
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.types import Command
from psycopg_pool import ConnectionPool
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

load_dotenv()

from app.agents.extractor import (
    _EXTENSION_MIME_MAP,
    MAX_FILE_BYTES,
    SUPPORTED_MIME_TYPES,
)
from app.db.postgres import get_connection, get_db_url, init_db
from app.graph.workflow import build_invoice_graph
from app.schemas.invoice import (
    DuplicateCheckResult,
    ExtractedInvoice,
    FraudSignalsResult,
    LineItem,
    MathVerificationResult,
    PolicyCheckResult,
    POMatchResult,
    TaxComplianceResult,
)

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
ESTIMATED_COST_PER_LLM_CALL_USD = float(os.getenv("ESTIMATED_COST_PER_LLM_CALL_USD", "0.00025"))


class TriageRequest(BaseModel):
    raw_text: str = Field(..., min_length=10, description="Raw invoice text to triage")
    thread_id: str | None = Field(None, description="Optional thread ID; auto-generated if omitted")


class ResumeRequest(BaseModel):
    decision: Literal["APPROVE", "REJECT", "DISPUTE"]
    notes: str = ""


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    # autocommit=True is required for PostgresSaver.setup() index creation
    pool = ConnectionPool(
        conninfo=get_db_url(),
        max_size=10,
        kwargs={"autocommit": True, "prepare_threshold": 0},
    )
    serde = JsonPlusSerializer(
        allowed_msgpack_modules=[
            LineItem,
            ExtractedInvoice,
            MathVerificationResult,
            POMatchResult,
            DuplicateCheckResult,
            PolicyCheckResult,
            TaxComplianceResult,
            FraudSignalsResult,
        ]
    )
    checkpointer = PostgresSaver(pool, serde=serde)
    checkpointer.setup()

    app.state.pool = pool
    app.state.graph = build_invoice_graph(checkpointer=checkpointer)
    yield
    pool.close()


app = FastAPI(
    title="Autonomous Invoice Triage & Reconciliation Agent",
    version="2.0.0",
    lifespan=lifespan,
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _dump_model(value):
    return value.model_dump() if value is not None else None


def _hash_text(raw_text: str) -> str:
    normalized = " ".join(raw_text.strip().lower().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _hash_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _lookup_submission(content_hash: str) -> str | None:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT thread_id FROM invoice_submissions WHERE content_hash = %s",
                (content_hash,),
            )
            row = cur.fetchone()
            return row["thread_id"] if row else None


def _record_submission(content_hash: str, thread_id: str) -> None:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO invoice_submissions (content_hash, thread_id)
                VALUES (%s, %s)
                ON CONFLICT (content_hash) DO NOTHING;
                """,
                (content_hash, thread_id),
            )


def _collect_anomalies(values: dict) -> list[str]:
    anomalies: list[str] = []
    math_check = values.get("math_check")
    if math_check and not math_check.is_valid:
        anomalies.append("MATH_ERROR")
    po = values.get("po_match")
    if po and not po.is_matched:
        anomalies.append("PO_GRN_MISMATCH")
    dup = values.get("duplicate_check")
    if dup and dup.is_duplicate:
        anomalies.append(dup.match_type)
    pol = values.get("policy_check")
    if pol and (not pol.is_compliant or pol.requires_manager_approval):
        anomalies.append("POLICY_FLAG")
    tax = values.get("tax_compliance")
    if tax and not tax.is_compliant:
        anomalies.append("GST_NON_COMPLIANT")
    fraud = values.get("fraud_signals")
    if fraud and fraud.split_invoice_detected:
        anomalies.append("SPLIT_INVOICE_SMURFING")
    if fraud and fraud.bank_change_detected:
        anomalies.append("BEC_BANK_CHANGE")
    if fraud and fraud.amount_anomaly_detected:
        anomalies.append("AMOUNT_ANOMALY")
    if values.get("security_flags"):
        anomalies.append("PROMPT_INJECTION_FLAG")
    return anomalies


def _record_run_metrics(
    thread_id: str,
    values: dict,
    total_latency_ms: float,
    node_latencies_ms: dict[str, float],
) -> None:
    llm_calls = int(values.get("llm_calls") or 0)
    est_cost = round(llm_calls * ESTIMATED_COST_PER_LLM_CALL_USD, 6)
    anomalies = _collect_anomalies(values)
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO run_metrics (
                    thread_id, status, total_latency_ms, node_latencies_ms,
                    llm_calls, retry_count, estimated_cost_usd, anomalies_detected
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    thread_id,
                    values.get("status"),
                    round(total_latency_ms, 2),
                    json.dumps(node_latencies_ms),
                    llm_calls,
                    int(values.get("retry_count") or 0),
                    est_cost,
                    json.dumps(anomalies),
                ),
            )


def _format_graph_response(
    thread_id: str,
    graph,
    config: dict,
    *,
    deduplicated: bool = False,
) -> dict:
    snapshot = graph.get_state(config)
    values = snapshot.values
    interrupts = []
    for task in snapshot.tasks:
        for intr in getattr(task, "interrupts", []):
            interrupts.append(intr.value)

    extracted = values.get("extracted_invoice")
    return {
        "thread_id": thread_id,
        "deduplicated": deduplicated,
        "is_paused": len(interrupts) > 0,
        "interrupt_payload": interrupts[0] if interrupts else None,
        "status": values.get("status"),
        "invoice_number": extracted.invoice_number if extracted else None,
        "extracted_invoice": _dump_model(extracted),
        "math_check": _dump_model(values.get("math_check")),
        "po_match": _dump_model(values.get("po_match")),
        "duplicate_check": _dump_model(values.get("duplicate_check")),
        "policy_check": _dump_model(values.get("policy_check")),
        "tax_compliance": _dump_model(values.get("tax_compliance")),
        "fraud_signals": _dump_model(values.get("fraud_signals")),
        "security_flags": values.get("security_flags", []),
        "llm_calls": values.get("llm_calls", 0),
        "human_decision": values.get("human_decision"),
        "human_notes": values.get("human_notes"),
        "audit_trail": values.get("audit_trail", []),
    }


def _initial_state(
    *,
    raw_text: str | None,
    file_path: str | None,
    thread_id: str,
    content_hash: str,
) -> dict:
    return {
        "raw_text": raw_text,
        "file_path": file_path,
        "thread_id": thread_id,
        "content_hash": content_hash,
        "security_flags": [],
        "llm_calls": 0,
        "retry_count": 0,
        "audit_trail": [],
        "human_decision": None,
        "human_notes": None,
    }


def _run_graph_timed(graph, initial_state: dict, config: dict, thread_id: str) -> dict:
    node_latencies: dict[str, float] = {}
    t_start = time.perf_counter()
    t_prev = t_start

    for update in graph.stream(initial_state, config=config, stream_mode="updates"):
        now = time.perf_counter()
        elapsed_ms = round((now - t_prev) * 1000, 1)
        t_prev = now
        for node_name in update:
            if node_name != "__interrupt__":
                node_latencies[node_name] = round(node_latencies.get(node_name, 0.0) + elapsed_ms, 1)

    total_ms = (time.perf_counter() - t_start) * 1000
    snapshot = graph.get_state(config)
    _record_run_metrics(thread_id, snapshot.values, total_ms, node_latencies)
    return node_latencies


async def _validate_and_read_upload(file: UploadFile) -> tuple[str, bytes]:
    filename = file.filename or ""
    ext = Path(filename).suffix.lower()
    content_type = (file.content_type or "").lower()

    mime_ok = content_type in SUPPORTED_MIME_TYPES
    ext_ok = ext in _EXTENSION_MIME_MAP
    if not mime_ok and not ext_ok:
        allowed = ", ".join(sorted(_EXTENSION_MIME_MAP))
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type '{ext or content_type or 'unknown'}'. Supported extensions: {allowed}",
        )

    suffix = ext if ext_ok else next(
        (k for k, v in _EXTENSION_MIME_MAP.items() if v == content_type),
        ".pdf",
    )

    chunks: list[bytes] = []
    total_bytes = 0
    while True:
        chunk = await file.read(1024 * 1024)
        if not chunk:
            break
        total_bytes += len(chunk)
        if total_bytes > MAX_FILE_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"File exceeds maximum allowed size of {MAX_FILE_BYTES // (1024 * 1024)} MB.",
            )
        chunks.append(chunk)

    if total_bytes == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    return suffix, b"".join(chunks)


def _sse_event(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


def _stream_graph_sse(
    graph,
    initial_state: dict,
    config: dict,
    thread_id: str,
    content_hash: str,
    temp_path: str | None = None,
):
    node_latencies: dict[str, float] = {}
    t_start = time.perf_counter()
    t_prev = t_start
    try:
        yield _sse_event("start", {"thread_id": thread_id})
        for update in graph.stream(initial_state, config=config, stream_mode="updates"):
            now = time.perf_counter()
            elapsed_ms = round((now - t_prev) * 1000, 1)
            t_prev = now
            for node_name, delta in update.items():
                if node_name == "__interrupt__":
                    continue
                node_latencies[node_name] = round(node_latencies.get(node_name, 0.0) + elapsed_ms, 1)
                status_val = delta.get("status") if isinstance(delta, dict) else None
                yield _sse_event(
                    "node",
                    {
                        "node": node_name,
                        "elapsed_ms": elapsed_ms,
                        "status": status_val,
                    },
                )

        total_ms = round((time.perf_counter() - t_start) * 1000, 1)
        snapshot = graph.get_state(config)
        _record_run_metrics(thread_id, snapshot.values, total_ms, node_latencies)
        _record_submission(content_hash, thread_id)
        result = _format_graph_response(thread_id, graph, config)
        result["total_latency_ms"] = total_ms
        result["node_latencies_ms"] = node_latencies
        yield _sse_event("complete", result)
    except Exception as exc:
        yield _sse_event("error", {"detail": str(exc)})
    finally:
        if temp_path and os.path.exists(temp_path):
            os.unlink(temp_path)


@app.get("/", include_in_schema=False)
def serve_dashboard():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Dashboard UI not found.")
    return FileResponse(index_path)


@app.post("/invoices/triage")
def start_triage(req: TriageRequest, force: bool = Query(False)):
    content_hash = _hash_text(req.raw_text)
    graph = app.state.graph

    if not force:
        existing_tid = _lookup_submission(content_hash)
        if existing_tid:
            existing_cfg = {"configurable": {"thread_id": existing_tid}}
            if graph.get_state(existing_cfg).values:
                return _format_graph_response(existing_tid, graph, existing_cfg, deduplicated=True)

    thread_id = req.thread_id or f"inv-{uuid.uuid4().hex[:8]}"
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 15}
    initial = _initial_state(
        raw_text=req.raw_text,
        file_path=None,
        thread_id=thread_id,
        content_hash=content_hash,
    )
    _run_graph_timed(graph, initial, config, thread_id)
    _record_submission(content_hash, thread_id)
    return _format_graph_response(thread_id, graph, config)


@app.post("/invoices/triage-stream")
def start_triage_stream(req: TriageRequest, force: bool = Query(False)):
    content_hash = _hash_text(req.raw_text)
    graph = app.state.graph

    if not force:
        existing_tid = _lookup_submission(content_hash)
        if existing_tid:
            existing_cfg = {"configurable": {"thread_id": existing_tid}}
            if graph.get_state(existing_cfg).values:
                payload = _format_graph_response(existing_tid, graph, existing_cfg, deduplicated=True)
                return StreamingResponse(
                    iter([_sse_event("complete", payload)]),
                    media_type="text/event-stream",
                )

    thread_id = req.thread_id or f"inv-{uuid.uuid4().hex[:8]}"
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 15}
    initial = _initial_state(
        raw_text=req.raw_text,
        file_path=None,
        thread_id=thread_id,
        content_hash=content_hash,
    )
    return StreamingResponse(
        _stream_graph_sse(graph, initial, config, thread_id, content_hash),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/invoices/triage-file")
async def start_triage_file(
    file: UploadFile = File(...),
    thread_id: str | None = Form(None),
    force: bool = Query(False),
):
    try:
        suffix, data = await _validate_and_read_upload(file)
    finally:
        await file.close()

    content_hash = _hash_bytes(data)
    graph = app.state.graph

    if not force:
        existing_tid = _lookup_submission(content_hash)
        if existing_tid:
            existing_cfg = {"configurable": {"thread_id": existing_tid}}
            if graph.get_state(existing_cfg).values:
                return _format_graph_response(existing_tid, graph, existing_cfg, deduplicated=True)

    temp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(data)
            temp_path = tmp.name

        resolved_thread_id = thread_id or f"inv-{uuid.uuid4().hex[:8]}"
        config = {"configurable": {"thread_id": resolved_thread_id}, "recursion_limit": 15}
        initial = _initial_state(
            raw_text=None,
            file_path=temp_path,
            thread_id=resolved_thread_id,
            content_hash=content_hash,
        )
        # Run sync graph in worker thread so MCP's asyncio.run() never collides with uvicorn's loop
        await run_in_threadpool(_run_graph_timed, graph, initial, config, resolved_thread_id)
        _record_submission(content_hash, resolved_thread_id)
        return _format_graph_response(resolved_thread_id, graph, config)
    finally:
        if temp_path and os.path.exists(temp_path):
            os.unlink(temp_path)


@app.post("/invoices/triage-file-stream")
async def start_triage_file_stream(
    file: UploadFile = File(...),
    thread_id: str | None = Form(None),
    force: bool = Query(False),
):
    try:
        suffix, data = await _validate_and_read_upload(file)
    finally:
        await file.close()

    content_hash = _hash_bytes(data)
    graph = app.state.graph

    if not force:
        existing_tid = _lookup_submission(content_hash)
        if existing_tid:
            existing_cfg = {"configurable": {"thread_id": existing_tid}}
            if graph.get_state(existing_cfg).values:
                payload = _format_graph_response(existing_tid, graph, existing_cfg, deduplicated=True)
                return StreamingResponse(
                    iter([_sse_event("complete", payload)]),
                    media_type="text/event-stream",
                )

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(data)
        temp_path = tmp.name

    resolved_thread_id = thread_id or f"inv-{uuid.uuid4().hex[:8]}"
    config = {"configurable": {"thread_id": resolved_thread_id}, "recursion_limit": 15}
    initial = _initial_state(
        raw_text=None,
        file_path=temp_path,
        thread_id=resolved_thread_id,
        content_hash=content_hash,
    )
    # Sync generator runs in Starlette's threadpool — safe for asyncio.run() inside MCP client
    return StreamingResponse(
        _stream_graph_sse(graph, initial, config, resolved_thread_id, content_hash, temp_path=temp_path),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/invoices/{thread_id}")
def get_triage_state(thread_id: str):
    config = {"configurable": {"thread_id": thread_id}}
    graph = app.state.graph
    snapshot = graph.get_state(config)
    if not snapshot.values:
        raise HTTPException(status_code=404, detail=f"Thread '{thread_id}' not found.")
    return _format_graph_response(thread_id, graph, config)


@app.get("/invoices/{thread_id}/history")
def get_triage_history(thread_id: str):
    """LangGraph Time-Travel Checkpoint Inspector."""
    config = {"configurable": {"thread_id": thread_id}}
    graph = app.state.graph
    snapshots = list(graph.get_state_history(config))
    if not snapshots:
        raise HTTPException(status_code=404, detail=f"Thread '{thread_id}' not found.")

    # Reverse to chronological order to compute changed keys cleanly
    chronological = list(reversed(snapshots))
    prev_values: dict = {}
    checkpoints: list[dict] = []

    for snap in chronological:
        vals = snap.values or {}
        changed_keys = sorted(
            k for k in set(vals.keys()) | set(prev_values.keys())
            if vals.get(k) != prev_values.get(k)
        )
        prev_values = dict(vals)
        checkpoints.append(
            {
                "checkpoint_id": snap.config["configurable"].get("checkpoint_id"),
                "next_nodes": list(snap.next or []),
                "status": vals.get("status"),
                "audit_trail_length": len(vals.get("audit_trail") or []),
                "created_at": snap.created_at,
                "metadata": snap.metadata or {},
                "changed_keys": changed_keys,
            }
        )

    return {
        "thread_id": thread_id,
        "checkpoint_count": len(checkpoints),
        "checkpoints": checkpoints,
    }


@app.get("/invoices/{thread_id}/export")
def export_audit_packet(
    thread_id: str,
    format: Literal["md", "json"] = Query("json"),
):
    config = {"configurable": {"thread_id": thread_id}}
    graph = app.state.graph
    snapshot = graph.get_state(config)
    if not snapshot.values:
        raise HTTPException(status_code=404, detail=f"Thread '{thread_id}' not found.")

    formatted = _format_graph_response(thread_id, graph, config)
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT idempotency_key, tool_name, payload, result, created_at
                FROM mcp_action_ledger
                WHERE thread_id = %s
                ORDER BY created_at ASC;
                """,
                (thread_id,),
            )
            ledger_rows = [
                {
                    **dict(r),
                    "created_at": r["created_at"].isoformat() if r["created_at"] else None,
                }
                for r in cur.fetchall()
            ]

    packet = {**formatted, "mcp_action_ledger": ledger_rows}

    if format == "json":
        return JSONResponse(
            content=packet,
            headers={"Content-Disposition": f'attachment; filename="audit-{thread_id}.json"'},
        )

    inv = packet["extracted_invoice"] or {}
    lines = [
        f"# Compliance Audit Packet — `{thread_id}`",
        "",
        f"- **Invoice Number**: `{packet.get('invoice_number') or 'N/A'}`",
        f"- **Vendor**: {inv.get('vendor_name', 'N/A')} (`{inv.get('vendor_gstin') or 'NO GSTIN'}`)",
        f"- **Grand Total**: {inv.get('currency', 'INR')} {inv.get('grand_total', 'N/A')}",
        f"- **Final Status**: `{packet.get('status')}`",
        f"- **Human Decision**: `{packet.get('human_decision') or 'N/A'}` ({packet.get('human_notes') or 'no notes'})",
        f"- **LLM Calls**: {packet.get('llm_calls', 0)}",
        "",
        "## Checks Summary",
        f"- **Math**: `{json.dumps(packet.get('math_check'))}`",
        f"- **3-Way PO/GRN Match**: `{json.dumps(packet.get('po_match'))}`",
        f"- **Duplicate Check**: `{json.dumps(packet.get('duplicate_check'))}`",
        f"- **GST Compliance**: `{json.dumps(packet.get('tax_compliance'))}`",
        f"- **Fraud Signals**: `{json.dumps(packet.get('fraud_signals'))}`",
        f"- **CRAG Policy**: `{json.dumps(packet.get('policy_check'))}`",
        f"- **Security Flags**: `{json.dumps(packet.get('security_flags'))}`",
        "",
        "## MCP Action Ledger",
    ]
    if ledger_rows:
        for row in ledger_rows:
            lines.append(f"- `{row['idempotency_key']}` → **{row['tool_name']}**: `{row['result']}`")
    else:
        lines.append("- No MCP actions executed yet.")

    lines.extend(["", "## Audit Trail"])
    for entry in packet.get("audit_trail", []):
        lines.append(f"- {entry}")

    return PlainTextResponse(
        content="\n".join(lines) + "\n",
        media_type="text/markdown",
        headers={"Content-Disposition": f'attachment; filename="audit-{thread_id}.md"'},
    )


@app.post("/invoices/{thread_id}/resume")
def resume_triage(thread_id: str, req: ResumeRequest):
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 15}
    graph = app.state.graph
    snapshot = graph.get_state(config)
    if not snapshot.values:
        raise HTTPException(status_code=404, detail=f"Thread '{thread_id}' not found.")

    has_interrupt = any(getattr(t, "interrupts", []) for t in snapshot.tasks)
    if not has_interrupt:
        raise HTTPException(
            status_code=409,
            detail=f"Thread '{thread_id}' is not paused for human review.",
        )

    graph.invoke(
        Command(resume={"decision": req.decision, "notes": req.notes}),
        config=config,
    )
    return _format_graph_response(thread_id, graph, config)


@app.get("/metrics/summary")
def get_metrics_summary():
    """Aggregated telemetry from run_metrics for the Dashboard Telemetry Bar."""
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT status, total_latency_ms, llm_calls, anomalies_detected
                FROM run_metrics
                ORDER BY created_at DESC
                LIMIT 1000;
                """
            )
            rows = cur.fetchall()

    total = len(rows)
    if total == 0:
        return {
            "total_processed": 0,
            "auto_approved_pct": 0.0,
            "human_reviewed_pct": 0.0,
            "fraud_or_duplicates_caught": 0,
            "avg_latency_ms": 0.0,
            "p95_latency_ms": 0.0,
            "avg_llm_calls": 0.0,
        }

    auto_cnt = sum(1 for r in rows if r["status"] in ("AUTO_APPROVED", "AUTO_APPROVE_CANDIDATE"))
    human_cnt = sum(
        1 for r in rows
        if r["status"] in ("NEEDS_HUMAN_REVIEW", "VENDOR_MATH_ERROR", "POTENTIAL_DUPLICATE", "HUMAN_APPROVED", "HUMAN_DISPUTED", "HUMAN_REJECTED")
    )
    fraud_dup_cnt = sum(
        1 for r in rows
        if any(
            a in (r["anomalies_detected"] or [])
            for a in (
                "EXACT_INVOICE_NUMBER",
                "SEMANTIC_VECTOR_MATCH",
                "SPLIT_INVOICE_SMURFING",
                "BEC_BANK_CHANGE",
                "AMOUNT_ANOMALY",
                "PROMPT_INJECTION_FLAG",
            )
        )
    )
    latencies = sorted(float(r["total_latency_ms"]) for r in rows)
    p95_idx = max(0, min(len(latencies) - 1, math.ceil(0.95 * len(latencies)) - 1))
    avg_lat = sum(latencies) / total
    avg_llm = sum(int(r["llm_calls"] or 0) for r in rows) / total

    return {
        "total_processed": total,
        "auto_approved_pct": round((auto_cnt / total) * 100, 1),
        "human_reviewed_pct": round((human_cnt / total) * 100, 1),
        "fraud_or_duplicates_caught": fraud_dup_cnt,
        "avg_latency_ms": round(avg_lat, 1),
        "p95_latency_ms": round(latencies[p95_idx], 1),
        "avg_llm_calls": round(avg_llm, 2),
    }
