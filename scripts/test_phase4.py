from dotenv import load_dotenv

load_dotenv()

from app.agents.duplicate_detector import _get_embeddings
from app.db.postgres import get_connection, init_db
from app.graph.workflow import build_invoice_graph


POLICIES = [
    (
        "AP Auto-Approval Threshold Policy",
        "approval",
        "Invoices with a Grand Total of INR 50,000 or less that pass 3-way PO/GRN matching "
        "may be auto-approved without manager sign-off. Any invoice strictly above INR 50,000 "
        "MUST require Human Manager Approval before payment.",
    ),
    (
        "GST Compliance Policy",
        "tax",
        "All domestic B2B supplier invoices above INR 10,000 must include a valid 15-character GSTIN. "
        "Missing GSTIN is a policy violation.",
    ),
    (
        "Office Travel Reimbursement Policy",
        "hr",
        "Employees traveling for client meetings may claim up to INR 2,500 per day for meals and cab fares.",
    ),
]


def seed_policies():
    init_db()
    emb = _get_embeddings()
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("TRUNCATE policy_documents RESTART IDENTITY;")
            for title, category, content in POLICIES:
                vec = emb.embed_query(f"{title}: {content}", output_dimensionality=768)
                cur.execute(
                    """
                    INSERT INTO policy_documents (doc_title, category, content, embedding)
                    VALUES (%s, %s, %s, %s)
                    """,
                    (title, category, content, vec),
                )


def main():
    print("Seeding AP Policy Documents into pgvector...")
    seed_policies()
    graph = build_invoice_graph()

    clean_small = """
    TAX INVOICE | Vendor: Sharma Packaging Solutions Pvt Ltd | GSTIN: 05AABCS1429B1Z0
    Invoice No: INV-2026-0891 | PO Ref: PO-4410 | Date: 18 Dec 2026
    1. Corrugated Shipping Boxes (5-ply) | Qty: 500 | Rate: 30.00 | Amount: 15000.00
    2. Industrial Stretch Wrap Rolls | Qty: 20 | Rate: 500.00 | Amount: 10000.00
    Subtotal: 25000.00 | CGST (9%): 2250.00 | SGST (9%): 2250.00 | Total Tax: 4500.00 | Grand Total: 29500.00
    """

    print("\n================ PHASE 4: 5-WAY PARALLEL + CRAG ================")
    state = graph.invoke(
        {"raw_text": clean_small, "file_path": None, "retry_count": 0, "audit_trail": [], "security_flags": [], "llm_calls": 0},
        config={"recursion_limit": 12},
    )
    print("Final Status:", state["status"])
    for log in state["audit_trail"]:
        print("  -", log)

    assert state["status"] == "AUTO_APPROVE_CANDIDATE"
    assert state["policy_check"].is_compliant is True
    assert state["policy_check"].requires_manager_approval is False
    print("\nPHASE 4 CRAG SUBGRAPH PASSED!")


if __name__ == "__main__":
    main()
