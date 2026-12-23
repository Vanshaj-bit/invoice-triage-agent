import json
from dotenv import load_dotenv

load_dotenv()

from app.agents.duplicate_detector import build_invoice_fingerprint, embed_invoice
from app.db.postgres import get_connection, init_db
from app.graph.workflow import build_invoice_graph
from app.schemas.invoice import ExtractedInvoice, LineItem


def seed_database():
    init_db()
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "TRUNCATE goods_receipts, purchase_orders, processed_invoices, vendor_memory RESTART IDENTITY CASCADE;"
            )

            # PO-4410: Clean intra-state order (05 -> 05 uses CGST + SGST)
            cur.execute(
                """
                INSERT INTO purchase_orders (po_number, vendor_name, vendor_gstin, expected_subtotal, items)
                VALUES (%s, %s, %s, %s, %s)
                """,
                (
                    "PO-4410",
                    "Sharma Packaging Solutions Pvt Ltd",
                    "05AABCS1429B1Z0",
                    25000.00,
                    json.dumps([
                        {"description": "Corrugated Shipping Boxes (5-ply)", "quantity": 500, "unit_price": 30.0},
                        {"description": "Industrial Stretch Wrap Rolls", "quantity": 20, "unit_price": 500.0},
                    ]),
                ),
            )
            cur.execute(
                """
                INSERT INTO goods_receipts (grn_number, po_number, received_items, received_date)
                VALUES (%s, %s, %s, %s)
                """,
                (
                    "GRN-9001",
                    "PO-4410",
                    json.dumps([
                        {"description": "Corrugated Shipping Boxes (5-ply)", "quantity": 500},
                        {"description": "Industrial Stretch Wrap Rolls", "quantity": 20},
                    ]),
                    "2026-12-17",
                ),
            )

            # PO-4415: Warehouse only received 400 boxes, even though 500 were ordered
            cur.execute(
                """
                INSERT INTO purchase_orders (po_number, vendor_name, vendor_gstin, expected_subtotal, items)
                VALUES (%s, %s, %s, %s, %s)
                """,
                (
                    "PO-4415",
                    "Metro Logistics Packaging",
                    "09AABCM9912C1ZK",
                    15000.00,
                    json.dumps([{"description": "Heavy Duty Cartons", "quantity": 500, "unit_price": 30.0}]),
                ),
            )
            cur.execute(
                """
                INSERT INTO goods_receipts (grn_number, po_number, received_items, received_date)
                VALUES (%s, %s, %s, %s)
                """,
                (
                    "GRN-9005",
                    "PO-4415",
                    json.dumps([{"description": "Heavy Duty Cartons", "quantity": 400}]),
                    "2026-12-19",
                ),
            )

            # Seed one already-paid invoice so pgvector can catch a sneaky re-billed duplicate
            paid_inv = ExtractedInvoice(
                invoice_number="INV-2026-0700",
                po_number="PO-4401",
                vendor_name="Kumaon Mineral Traders",
                vendor_gstin="05AADCK1122E1ZA",
                invoice_date="2026-12-10",
                line_items=[LineItem(description="Fine Soapstone Bags (50kg)", quantity=100, unit_price=400.0, line_total=40000.0)],
                subtotal=40000.0,
                tax_amount=7200.0,
                cgst_amount=3600.0,
                sgst_amount=3600.0,
                grand_total=47200.0,
            )
            vec = embed_invoice(paid_inv)
            cur.execute(
                """
                INSERT INTO processed_invoices (invoice_number, vendor_gstin, vendor_name, grand_total, summary_text, embedding, invoice_date)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    paid_inv.invoice_number,
                    paid_inv.vendor_gstin,
                    paid_inv.vendor_name,
                    paid_inv.grand_total,
                    build_invoice_fingerprint(paid_inv),
                    vec,
                    paid_inv.invoice_date,
                ),
            )


def main():
    print("Seeding PostgreSQL + pgvector...")
    seed_database()
    graph = build_invoice_graph()

    cases = [
        (
            "1. CLEAN 3-WAY MATCH",
            """TAX INVOICE | Vendor: Sharma Packaging Solutions Pvt Ltd | GSTIN: 05AABCS1429B1Z0
            Invoice No: INV-2026-0891 | PO Ref: PO-4410 | Date: 18 Dec 2026
            1. Corrugated Shipping Boxes (5-ply) | Qty: 500 | Rate: 30.00 | Amount: 15000.00
            2. Industrial Stretch Wrap Rolls | Qty: 20 | Rate: 500.00 | Amount: 10000.00
            Subtotal: 25000.00 | CGST (9%): 2250.00 | SGST (9%): 2250.00 | Total Tax: 4500.00 | Grand Total: 29500.00""",
            "AUTO_APPROVE_CANDIDATE",
        ),
        (
            "2. SHORT-SHIPPED (GRN MISMATCH)",
            """TAX INVOICE | Vendor: Metro Logistics Packaging | GSTIN: 09AABCM9912C1ZK
            Invoice No: INV-2026-0915 | PO Ref: PO-4415 | Date: 20 Dec 2026
            1. Heavy Duty Cartons | Qty: 500 | Rate: 30.00 | Amount: 15000.00
            Subtotal: 15000.00 | IGST (18%): 2700.00 | Grand Total: 17700.00""",
            "NEEDS_HUMAN_REVIEW",
        ),
        (
            "3. SNEAKY SEMANTIC DUPLICATE",
            """TAX INVOICE | Vendor: Kumaon Mineral Traders | GSTIN: 05AADCK1122E1ZA
            Invoice No: INV-2026-0700-REV | PO Ref: PO-4401 | Date: 21 Dec 2026
            1. Fine Soapstone Bags (50kg) | Qty: 100 | Rate: 400.00 | Amount: 40000.00
            Subtotal: 40000.00 | CGST (9%): 3600.00 | SGST (9%): 3600.00 | Total Tax: 7200.00 | Grand Total: 47200.00""",
            "POTENTIAL_DUPLICATE",
        ),
    ]

    for label, text, expected in cases:
        print(f"\n================ {label} ================")
        state = graph.invoke(
            {"raw_text": text, "file_path": None, "retry_count": 0, "audit_trail": [], "security_flags": [], "llm_calls": 0},
            config={"recursion_limit": 10},
        )
        print("Final Status:", state["status"])
        for log in state["audit_trail"]:
            print("  -", log)
        assert state["status"] == expected, f"Expected {expected}, got {state['status']}"

    print("\nALL PHASE 3 ASSERTIONS PASSED.")


if __name__ == "__main__":
    main()
