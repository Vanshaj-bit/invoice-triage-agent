import uuid
from dotenv import load_dotenv

load_dotenv()

from fastapi.testclient import TestClient

from app.db.postgres import get_connection, init_db
from app.main import app


CLEAN_INVOICE = """
TAX INVOICE | Vendor: Sharma Packaging Solutions Pvt Ltd | GSTIN: 05AABCS1429B1Z0
Invoice No: INV-2026-0891 | PO Ref: PO-4410 | Date: 18 Dec 2026
1. Corrugated Shipping Boxes (5-ply) | Qty: 500 | Rate: 30.00 | Amount: 15000.00
2. Industrial Stretch Wrap Rolls | Qty: 20 | Rate: 500.00 | Amount: 10000.00
Subtotal: 25000.00 | CGST (9%): 2250.00 | SGST (9%): 2250.00 | Total Tax: 4500.00 | Grand Total: 29500.00
"""


def seed_high_risk_vendor() -> None:
    init_db()
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO vendor_memory (
                    vendor_key, vendor_name, total_invoices, approved_count, dispute_count, last_note
                )
                VALUES (%s, %s, %s, %s, %s, %s)
                ON CONFLICT (vendor_key) DO UPDATE SET
                    vendor_name = EXCLUDED.vendor_name,
                    total_invoices = EXCLUDED.total_invoices,
                    approved_count = EXCLUDED.approved_count,
                    dispute_count = EXCLUDED.dispute_count,
                    last_note = EXCLUDED.last_note,
                    updated_at = CURRENT_TIMESTAMP;
                """,
                (
                    "05AABCS1429B1Z0",
                    "Sharma Packaging Solutions Pvt Ltd",
                    2,
                    0,
                    2,
                    "Prior quantity disputes",
                ),
            )


def get_vendor_row(vendor_key: str) -> dict:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT * FROM vendor_memory WHERE vendor_key = %s", (vendor_key,))
            return dict(cur.fetchone())


def main() -> None:
    print("Seeding high-risk vendor memory for Sharma Packaging Solutions Pvt Ltd...")
    seed_high_risk_vendor()

    thread_id = f"phase6-{uuid.uuid4().hex[:8]}"
    with TestClient(app) as client:
        print("\n================ 1. START TRIAGE (HIGH-RISK VENDOR) ================")
        r1 = client.post("/invoices/triage?force=true", json={"raw_text": CLEAN_INVOICE, "thread_id": thread_id})
        assert r1.status_code == 200, r1.text
        d1 = r1.json()
        print("Paused:", d1["is_paused"], "| Status:", d1["status"])
        for log in d1["audit_trail"]:
            print("  -", log)

        assert d1["is_paused"] is True, "Expected high-risk vendor to pause for human review"
        assert d1["status"] == "NEEDS_HUMAN_REVIEW", f"Expected NEEDS_HUMAN_REVIEW, got {d1['status']}"
        assert any("high_risk=True" in log for log in d1["audit_trail"])

        print("\n================ 2. RESUME WITH APPROVE (MCP + MEMORY) ================")
        r2 = client.post(
            f"/invoices/{thread_id}/resume",
            json={"decision": "APPROVE", "notes": "Verified delivery manually with plant manager"},
        )
        assert r2.status_code == 200, r2.text
        d2 = r2.json()
        print("Paused:", d2["is_paused"], "| Status:", d2["status"])
        for log in d2["audit_trail"]:
            print("  -", log)

        assert d2["is_paused"] is False
        assert d2["status"] == "HUMAN_APPROVED"
        assert any("ERP_PAYMENT_QUEUED" in log for log in d2["audit_trail"])

        print("\n================ 3. VERIFY 409 CONFLICT ON RE-RESUME ================")
        r3 = client.post(
            f"/invoices/{thread_id}/resume",
            json={"decision": "REJECT", "notes": "Should be blocked"},
        )
        print("Re-resume status code:", r3.status_code, "| Detail:", r3.json().get("detail"))
        assert r3.status_code == 409

    row = get_vendor_row("05AABCS1429B1Z0")
    print("\nUpdated vendor_memory row:", row)
    assert row["total_invoices"] == 3
    assert row["approved_count"] == 1
    assert row["dispute_count"] == 2
    print("\nALL PHASE 6 ASSERTIONS PASSED!")


if __name__ == "__main__":
    main()
