from functools import lru_cache
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from app.db.postgres import get_connection
from app.schemas.invoice import DuplicateCheckResult, ExtractedInvoice

SIMILARITY_THRESHOLD = 0.92


@lru_cache(maxsize=1)
def _get_embeddings() -> GoogleGenerativeAIEmbeddings:
    return GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")


def build_invoice_fingerprint(invoice: ExtractedInvoice) -> str:
    items_str = "; ".join(
        f"{i.description} (qty={i.quantity}, rate={i.unit_price})" for i in invoice.line_items
    )
    return (
        f"Vendor: {invoice.vendor_name} | GSTIN: {invoice.vendor_gstin} | "
        f"PO: {invoice.po_number} | Total: {invoice.grand_total} | Items: {items_str}"
    )


def embed_invoice(invoice: ExtractedInvoice) -> list[float]:
    text = build_invoice_fingerprint(invoice)
    return _get_embeddings().embed_query(text, output_dimensionality=768)


def check_duplicate_invoice(invoice: ExtractedInvoice) -> DuplicateCheckResult:
    """Hybrid check: 1) Exact SQL invoice_number match, 2) pgvector cosine similarity."""
    with get_connection() as conn:
        with conn.cursor() as cur:
            # 1. Exact SQL Match
            cur.execute(
                """
                SELECT invoice_number, grand_total
                FROM processed_invoices
                WHERE invoice_number = %s AND (vendor_gstin = %s OR vendor_name = %s)
                LIMIT 1;
                """,
                (invoice.invoice_number, invoice.vendor_gstin, invoice.vendor_name),
            )
            exact = cur.fetchone()
            if exact:
                return DuplicateCheckResult(
                    is_duplicate=True,
                    match_type="EXACT_INVOICE_NUMBER",
                    matched_invoice_number=exact["invoice_number"],
                    similarity_score=1.0,
                    details=f"Exact duplicate of already processed invoice {exact['invoice_number']}.",
                )

            # 2. Semantic Vector Match via pgvector cosine distance (<=>)
            vec = embed_invoice(invoice)
            cur.execute(
                """
                SELECT invoice_number, 1 - (embedding <=> %s::vector) AS similarity
                FROM processed_invoices
                ORDER BY embedding <=> %s::vector
                LIMIT 1;
                """,
                (vec, vec),
            )
            nearest = cur.fetchone()
            if nearest and float(nearest["similarity"]) >= SIMILARITY_THRESHOLD:
                score = round(float(nearest["similarity"]), 4)
                return DuplicateCheckResult(
                    is_duplicate=True,
                    match_type="SEMANTIC_VECTOR_MATCH",
                    matched_invoice_number=nearest["invoice_number"],
                    similarity_score=score,
                    details=(
                        f"High semantic similarity ({score}) to previously processed invoice "
                        f"{nearest['invoice_number']} despite different invoice number."
                    ),
                )

    return DuplicateCheckResult(
        is_duplicate=False,
        match_type="NONE",
        similarity_score=0.0,
        details="No exact or semantic duplicate found.",
    )
