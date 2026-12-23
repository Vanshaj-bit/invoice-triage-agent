from typing import Literal
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from app.agents.duplicate_detector import check_duplicate_invoice
from app.agents.extractor import extract_invoice, verify_invoice_math
from app.agents.fraud_signals import evaluate_fraud_signals, insert_processed_invoice
from app.agents.po_matcher import run_three_way_match
from app.agents.policy_rag import build_policy_crag_subgraph
from app.agents.security import scan_for_prompt_injection, scan_invoice_security
from app.agents.tax_compliance import check_gst_compliance
from app.agents.vendor_memory import get_vendor_profile, record_vendor_outcome
from app.graph.state import InvoiceGraphState
from app.mcp_server.client import call_mcp_tool_idempotent

MAX_EXTRACTION_RETRIES = 2


def extract_node(state: InvoiceGraphState) -> dict:
    attempt = state.get("retry_count", 0) + 1
    feedback = None
    prev_check = state.get("math_check")
    if prev_check and not prev_check.is_valid:
        feedback = "\n".join(prev_check.discrepancies)

    # Pre-scan raw_text before calling the LLM (only on attempt #1 to avoid duplicates)
    pre_flags: list[str] = []
    if attempt == 1 and state.get("raw_text"):
        pre_flags = scan_for_prompt_injection(state.get("raw_text"), source="raw_text")

    invoice = extract_invoice(
        raw_text=state.get("raw_text"),
        file_path=state.get("file_path"),
        retry_feedback=feedback,
    )

    # Post-scan extracted text fields (catches injections hidden inside PDFs/images)
    post_flags = scan_invoice_security(raw_text=None, invoice=invoice)
    all_new_flags = pre_flags + post_flags

    audit = [f"[extract_node] Attempt #{attempt}: Extracted {invoice.invoice_number}"]
    if all_new_flags:
        audit.append(f"[extract_node] SECURITY WARNING: {all_new_flags}")

    return {
        "extracted_invoice": invoice,
        "retry_count": attempt,
        "llm_calls": 1,
        "security_flags": all_new_flags,
        "status": "EXTRACTED",
        "audit_trail": audit,
    }


def verify_math_node(state: InvoiceGraphState) -> dict:
    result = verify_invoice_math(state["extracted_invoice"])
    if result.is_valid:
        suffix = f" ({'; '.join(result.notes)})" if result.notes else ""
        return {
            "math_check": result,
            "status": "MATH_PASSED",
            "audit_trail": [f"[verify_math_node] PASSED: Arithmetic verified.{suffix}"],
        }
    return {
        "math_check": result,
        "status": "MATH_FAILED",
        "audit_trail": [f"[verify_math_node] FAILED (Attempt #{state['retry_count']}): {result.discrepancies}"],
    }


def flag_math_error_node(state: InvoiceGraphState) -> dict:
    return {
        "status": "VENDOR_MATH_ERROR",
        "audit_trail": ["[flag_math_error_node] Confirmed vendor billing error after max retries."],
    }


def po_match_node(state: InvoiceGraphState) -> dict:
    """Parallel Branch A: 3-Way Match against PO & GRN with fuzzy line-item matching."""
    result = run_three_way_match(state["extracted_invoice"])
    msg = "PASSED 3-Way Match" if result.is_matched else f"FAILED 3-Way Match: {result.discrepancies}"
    return {
        "po_match": result,
        "audit_trail": [f"[po_match_node] {msg}"],
    }


def duplicate_check_node(state: InvoiceGraphState) -> dict:
    """Parallel Branch B: Hybrid SQL + pgvector Duplicate Detection."""
    result = check_duplicate_invoice(state["extracted_invoice"])
    return {
        "duplicate_check": result,
        "audit_trail": [f"[duplicate_check_node] {result.match_type}: {result.details}"],
    }


def policy_check_node(state: InvoiceGraphState) -> dict:
    """Parallel Branch C: Hybrid RRF + Batched CRAG Policy Subgraph."""
    inv = state["extracted_invoice"]
    crag = build_policy_crag_subgraph()
    out = crag.invoke(
        {
            "invoice": inv,
            "query": f"Approval threshold and payment policy for {inv.vendor_name} amount {inv.grand_total}",
            "retrieved_docs": [],
            "relevant_docs": [],
            "rewrite_count": 0,
            "llm_calls": 0,
            "policy_result": None,
        },
        config={"recursion_limit": 8},
    )
    res = out["policy_result"]
    return {
        "policy_check": res,
        "llm_calls": out.get("llm_calls", 0),
        "audit_trail": [
            f"[policy_check_node] Compliant={res.is_compliant}, ManagerApproval={res.requires_manager_approval} | {res.reasoning}"
        ],
    }


def tax_compliance_node(state: InvoiceGraphState) -> dict:
    """Parallel Branch D: Deterministic GSTIN Mod-36 & intra/inter-state tax-split validator."""
    result = check_gst_compliance(state["extracted_invoice"])
    msg = "PASSED GST Compliance" if result.is_compliant else f"FAILED GST Compliance: {result.discrepancies}"
    return {
        "tax_compliance": result,
        "audit_trail": [f"[tax_compliance_node] {msg}"],
    }


def fraud_signals_node(state: InvoiceGraphState) -> dict:
    """Parallel Branch E: Split-invoice smurfing, BEC bank change, and amount anomaly checks."""
    result = evaluate_fraud_signals(state["extracted_invoice"])
    msg = (
        f"Risk={result.risk_level} | Flags={result.flags}"
        if result.is_suspicious
        else f"Risk=LOW | 72h_total={result.rolling_72h_total:.2f} ({result.rolling_72h_count} inv)"
    )
    return {
        "fraud_signals": result,
        "audit_trail": [f"[fraud_signals_node] {msg}"],
    }


def triage_node(state: InvoiceGraphState) -> dict:
    dup = state["duplicate_check"]
    po = state["po_match"]
    pol = state["policy_check"]
    tax = state["tax_compliance"]
    fraud = state["fraud_signals"]
    sec_flags = state.get("security_flags") or []
    profile = get_vendor_profile(state["extracted_invoice"])

    if dup.is_duplicate:
        status = "POTENTIAL_DUPLICATE"
    elif (
        fraud.is_suspicious
        or not tax.is_compliant
        or len(sec_flags) > 0
        or profile["is_high_risk"]
        or not po.is_matched
        or not pol.is_compliant
        or pol.requires_manager_approval
    ):
        status = "NEEDS_HUMAN_REVIEW"
    else:
        status = "AUTO_APPROVE_CANDIDATE"

    return {
        "status": status,
        "audit_trail": [
            f"[triage_node] Vendor memory: disputes={profile['dispute_count']}, high_risk={profile['is_high_risk']}",
            f"[triage_node] Final decision -> {status}",
        ],
    }


def human_review_node(state: InvoiceGraphState) -> dict:
    """HITL Gate: Pauses graph execution and waits for a human manager's decision."""
    inv = state["extracted_invoice"]
    tax = state.get("tax_compliance")
    fraud = state.get("fraud_signals")
    review_packet = {
        "message": "Human review required before payment or vendor dispute.",
        "status": state["status"],
        "invoice_number": inv.invoice_number if inv else None,
        "vendor_name": inv.vendor_name if inv else None,
        "grand_total": inv.grand_total if inv else None,
        "math_discrepancies": state["math_check"].discrepancies if state.get("math_check") else [],
        "po_discrepancies": state["po_match"].discrepancies if state.get("po_match") else [],
        "tax_discrepancies": tax.discrepancies if tax else [],
        "fraud_risk_level": fraud.risk_level if fraud else None,
        "fraud_flags": fraud.flags if fraud else [],
        "security_flags": state.get("security_flags") or [],
        "duplicate_details": state["duplicate_check"].details if state.get("duplicate_check") else None,
        "policy_reasoning": state["policy_check"].reasoning if state.get("policy_check") else None,
        "allowed_decisions": ["APPROVE", "REJECT", "DISPUTE"],
    }

    response = interrupt(review_packet)

    decision = response.get("decision", "REJECT").upper()
    notes = response.get("notes", "")

    return {
        "human_decision": decision,
        "human_notes": notes,
        "status": f"HUMAN_{decision}D",  # e.g., HUMAN_APPROVED, HUMAN_REJECTED, HUMAN_DISPUTED
        "audit_trail": [f"[human_review_node] Human reviewer decided: {decision} (Notes: {notes})"],
    }


def finalize_node(state: InvoiceGraphState) -> dict:
    """Terminal node: Updates vendor memory, persists approved invoice, and runs replay-safe MCP action."""
    inv = state["extracted_invoice"]
    notes = state.get("human_notes") or ""
    thread_id = state.get("thread_id")
    content_hash = state.get("content_hash")
    final_status = state["status"]

    if final_status == "AUTO_APPROVE_CANDIDATE":
        final_status = "AUTO_APPROVED"
        log = "[finalize_node] Invoice auto-approved and queued for payment."
    elif final_status == "HUMAN_APPROVED":
        log = "[finalize_node] Invoice manually approved by manager and queued for payment."
    else:
        log = f"[finalize_node] Invoice closed with status={final_status}. No payment released."

    record_vendor_outcome(inv, final_status, notes)

    if final_status in ("AUTO_APPROVED", "HUMAN_APPROVED"):
        insert_processed_invoice(inv, thread_id=thread_id, content_hash=content_hash)
        tool_name = "queue_erp_payment"
        arguments = {
            "invoice_number": inv.invoice_number,
            "vendor_name": inv.vendor_name,
            "amount": inv.grand_total,
            "currency": inv.currency,
        }
    else:
        tool_name = "draft_vendor_dispute_email"
        arguments = {
            "invoice_number": inv.invoice_number,
            "vendor_name": inv.vendor_name,
            "reason": notes or final_status,
        }

    idempotency_key = f"{thread_id or inv.invoice_number}:{tool_name}"
    mcp_output, replayed = call_mcp_tool_idempotent(
        idempotency_key=idempotency_key,
        thread_id=thread_id,
        tool_name=tool_name,
        arguments=arguments,
    )
    replay_note = " (replayed from ledger)" if replayed else ""

    return {
        "status": final_status,
        "audit_trail": [
            log,
            f"[finalize_node] MCP tool output{replay_note} -> {mcp_output}",
        ],
    }


def route_after_math(state: InvoiceGraphState) -> list[str] | Literal["extract", "flag_math_error"]:
    """Returning a list of node names triggers LangGraph 5-way parallel fan-out!"""
    if state["math_check"].is_valid:
        return ["po_match", "duplicate_check", "policy_check", "tax_compliance", "fraud_signals"]
    if state["retry_count"] < MAX_EXTRACTION_RETRIES:
        return "extract"
    return "flag_math_error"


def route_after_triage(state: InvoiceGraphState) -> Literal["human_review", "finalize"]:
    if state["status"] == "AUTO_APPROVE_CANDIDATE":
        return "finalize"
    return "human_review"


def build_invoice_graph(checkpointer=None):
    builder = StateGraph(InvoiceGraphState)

    builder.add_node("extract", extract_node)
    builder.add_node("verify_math", verify_math_node)
    builder.add_node("flag_math_error", flag_math_error_node)
    builder.add_node("po_match", po_match_node)
    builder.add_node("duplicate_check", duplicate_check_node)
    builder.add_node("policy_check", policy_check_node)
    builder.add_node("tax_compliance", tax_compliance_node)
    builder.add_node("fraud_signals", fraud_signals_node)
    builder.add_node("triage", triage_node)
    builder.add_node("human_review", human_review_node)
    builder.add_node("finalize", finalize_node)

    builder.add_edge(START, "extract")
    builder.add_edge("extract", "verify_math")
    builder.add_conditional_edges(
        "verify_math",
        route_after_math,
        [
            "extract",
            "flag_math_error",
            "po_match",
            "duplicate_check",
            "policy_check",
            "tax_compliance",
            "fraud_signals",
        ],
    )
    builder.add_edge("flag_math_error", "human_review")
    builder.add_edge(
        ["po_match", "duplicate_check", "policy_check", "tax_compliance", "fraud_signals"],
        "triage",
    )
    builder.add_conditional_edges(
        "triage",
        route_after_triage,
        {"human_review": "human_review", "finalize": "finalize"},
    )
    builder.add_edge("human_review", "finalize")
    builder.add_edge("finalize", END)

    return builder.compile(checkpointer=checkpointer)
