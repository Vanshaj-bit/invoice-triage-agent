import os
from functools import lru_cache
import random
import time
from typing import Literal
from typing_extensions import TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai.chat_models import GoogleAPIError, GoogleRateLimitError
from langgraph.graph import END, START, StateGraph

from app.agents.duplicate_detector import _get_embeddings
from app.db.postgres import get_connection
from app.schemas.invoice import DocumentGradeBatch, ExtractedInvoice, PolicyCheckResult

MAX_REWRITES = 1
RRF_K = 60


class PolicySubgraphState(TypedDict):
    invoice: ExtractedInvoice
    query: str
    retrieved_docs: list[dict]
    relevant_docs: list[dict]
    rewrite_count: int
    llm_calls: int
    policy_result: PolicyCheckResult | None


@lru_cache(maxsize=4)
def _build_llm(model_name: str, fallback_model: str):
    primary = ChatGoogleGenerativeAI(model=model_name, timeout=60, max_retries=3)
    if fallback_model and fallback_model != model_name:
        fallback = ChatGoogleGenerativeAI(model=fallback_model, timeout=60, max_retries=2)
        return primary.with_fallbacks([fallback])
    return primary


def _get_llm():
    model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    fallback = os.getenv("GEMINI_FALLBACK_MODEL", "").strip()
    return _build_llm(model, fallback)


def _invoke_with_backoff(runnable, messages, max_attempts: int = 3, base_delay: float = 1.5):
    for attempt in range(1, max_attempts + 1):
        try:
            return runnable.invoke(messages)
        except (GoogleRateLimitError, GoogleAPIError):
            if attempt == max_attempts:
                raise
            sleep_s = base_delay * (2 ** (attempt - 1)) + random.uniform(0.1, 0.5)
            time.sleep(sleep_s)


def compute_rrf_score(
    rank_vec: int | None,
    rank_fts: int | None,
    k: int = RRF_K,
) -> float:
    """Reciprocal Rank Fusion (RRF): 1 / (k + rank_vec) + 1 / (k + rank_fts)."""
    score = 0.0
    if rank_vec is not None:
        score += 1.0 / (k + rank_vec)
    if rank_fts is not None:
        score += 1.0 / (k + rank_fts)
    return round(score, 6)


def retrieve_policies_node(state: PolicySubgraphState) -> dict:
    """Step 1: True Hybrid Search using SQL Reciprocal Rank Fusion (pgvector + PostgreSQL FTS)."""
    query_text = state["query"]
    vec = _get_embeddings().embed_query(query_text, output_dimensionality=768)
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                WITH vec_hits AS (
                    SELECT id,
                           1 - (embedding <=> %s::vector) AS similarity,
                           RANK() OVER (ORDER BY embedding <=> %s::vector) AS rank_vec
                    FROM policy_documents
                    ORDER BY embedding <=> %s::vector
                    LIMIT 10
                ),
                fts_hits AS (
                    SELECT id,
                           ts_rank(search_tsv, websearch_to_tsquery('english', %s)) AS fts_score,
                           RANK() OVER (
                               ORDER BY ts_rank(search_tsv, websearch_to_tsquery('english', %s)) DESC
                           ) AS rank_fts
                    FROM policy_documents
                    WHERE search_tsv @@ websearch_to_tsquery('english', %s)
                    LIMIT 10
                )
                SELECT p.doc_title,
                       p.category,
                       p.content,
                       COALESCE(v.similarity, 0.0) AS similarity,
                       COALESCE(1.0 / (%s + v.rank_vec), 0.0)
                         + COALESCE(1.0 / (%s + f.rank_fts), 0.0) AS rrf_score
                FROM vec_hits v
                FULL OUTER JOIN fts_hits f ON v.id = f.id
                JOIN policy_documents p ON p.id = COALESCE(v.id, f.id)
                ORDER BY rrf_score DESC
                LIMIT 3;
                """,
                (vec, vec, vec, query_text, query_text, query_text, RRF_K, RRF_K),
            )
            docs = [dict(row) for row in cur.fetchall()]
    return {"retrieved_docs": docs}


def grade_documents_node(state: PolicySubgraphState) -> dict:
    """Step 2 (CRAG): Batch-grades all retrieved chunks in a single LLM call.

    Fallback-safe: if the LLM omits any doc_index, that ungraded chunk is
    conservatively retained rather than silently dropping a compliance rule.
    """
    docs = state["retrieved_docs"]
    if not docs:
        return {"relevant_docs": []}

    grader = _get_llm().with_structured_output(DocumentGradeBatch)
    inv = state["invoice"]

    chunks_block = "\n\n".join(
        f"[doc_index={idx}] ({doc['doc_title']}):\n{doc['content']}"
        for idx, doc in enumerate(docs)
    )
    prompt = (
        f"Invoice context: Vendor={inv.vendor_name}, Total={inv.currency} {inv.grand_total}, "
        f"PO={inv.po_number}.\n\n"
        f"Policy Chunks:\n{chunks_block}\n\n"
        "Grade EVERY policy chunk by its 0-based doc_index. Set is_relevant=True only if the "
        "chunk directly applies to deciding approval, payment terms, tax compliance, or policy "
        "violations for this invoice."
    )
    batch: DocumentGradeBatch | None = _invoke_with_backoff(grader, [HumanMessage(content=prompt)])
    calls = state.get("llm_calls", 0) + 1

    graded_map: dict[int, bool] = {}
    for g in (batch.grades if batch else []):
        if 0 <= g.doc_index < len(docs):
            graded_map[g.doc_index] = g.is_relevant

    relevant = [
        doc
        for idx, doc in enumerate(docs)
        if graded_map.get(idx, True)  # keep any chunk omitted by the LLM as a safety fallback
    ]
    return {"relevant_docs": relevant, "llm_calls": calls}


def rewrite_query_node(state: PolicySubgraphState) -> dict:
    """Step 3 (CRAG Loop): Rewrites search query if no relevant policy chunks were found."""
    inv = state["invoice"]
    rewritten = (
        f"Accounts payable invoice approval threshold limit payment terms vendor compliance "
        f"{inv.vendor_name} {inv.grand_total}"
    )
    return {
        "query": rewritten,
        "rewrite_count": state.get("rewrite_count", 0) + 1,
    }


def evaluate_policy_node(state: PolicySubgraphState) -> dict:
    """Step 4: Synthesizes final compliance & manager-approval decision from verified chunks."""
    inv = state["invoice"]
    docs = state["relevant_docs"]

    if not docs:
        return {
            "policy_result": PolicyCheckResult(
                is_compliant=True,
                requires_manager_approval=True,
                applied_policies=[],
                violations=[],
                reasoning="No matching policy found; defaulting to human manager review for safety.",
            )
        }

    evaluator = _get_llm().with_structured_output(PolicyCheckResult)
    context = "\n\n".join(f"[{d['doc_title']}]\n{d['content']}" for d in docs)
    messages = [
        SystemMessage(
            content=(
                "You are an Accounts Payable compliance auditor. Evaluate the invoice strictly against "
                "the provided company policies. Do not invent rules not present in the context."
            )
        ),
        HumanMessage(
            content=(
                f"Invoice:\nVendor: {inv.vendor_name}\nGSTIN: {inv.vendor_gstin}\n"
                f"PO: {inv.po_number}\nGrand Total: {inv.currency} {inv.grand_total}\n\n"
                f"Verified Company Policies:\n{context}"
            )
        ),
    ]
    result: PolicyCheckResult = _invoke_with_backoff(evaluator, messages)
    return {"policy_result": result, "llm_calls": state.get("llm_calls", 0) + 1}


def route_after_grading(state: PolicySubgraphState) -> Literal["rewrite_query", "evaluate_policy"]:
    if state["relevant_docs"] or state.get("rewrite_count", 0) >= MAX_REWRITES:
        return "evaluate_policy"
    return "rewrite_query"


@lru_cache(maxsize=1)
def build_policy_crag_subgraph():
    builder = StateGraph(PolicySubgraphState)
    builder.add_node("retrieve", retrieve_policies_node)
    builder.add_node("grade", grade_documents_node)
    builder.add_node("rewrite_query", rewrite_query_node)
    builder.add_node("evaluate_policy", evaluate_policy_node)

    builder.add_edge(START, "retrieve")
    builder.add_edge("retrieve", "grade")
    builder.add_conditional_edges(
        "grade",
        route_after_grading,
        {"rewrite_query": "rewrite_query", "evaluate_policy": "evaluate_policy"},
    )
    builder.add_edge("rewrite_query", "retrieve")
    builder.add_edge("evaluate_policy", END)

    return builder.compile()
