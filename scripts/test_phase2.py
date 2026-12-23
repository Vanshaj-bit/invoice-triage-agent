from dotenv import load_dotenv

load_dotenv()

from app.graph.workflow import build_invoice_graph

CLEAN_INVOICE = """
TAX INVOICE
Vendor: Sharma Packaging Solutions Pvt Ltd
GSTIN: 05AABCS1429B1Z5
Invoice No: INV-2026-0891 | PO Ref: PO-4410 | Date: 18 Dec 2026
Items:
1. Corrugated Shipping Boxes (5-ply) | Qty: 500 | Rate: 30.00 | Amount: 15000.00
2. Industrial Stretch Wrap Rolls     | Qty: 20  | Rate: 500.00 | Amount: 10000.00
Subtotal: 25000.00 | IGST (18%): 4500.00 | Grand Total: INR 29500.00
"""

BAD_MATH_INVOICE = """
TAX INVOICE
Vendor: Apex Raw Materials Co.
GSTIN: 07AADCA8821K1Z2
Invoice No: INV-2026-0904 | PO Ref: PO-4412 | Date: 20 Dec 2026
Items:
1. High-Grade Industrial Resin (kg) | Qty: 100 | Rate: 250.00 | Amount: 25000.00
Subtotal: 25000.00 | GST (18%): 4500.00 | Grand Total: INR 31500.00
"""


def main():
    graph = build_invoice_graph()

    print("\n================ CLEAN INVOICE ================")
    clean_state = graph.invoke(
        {"raw_text": CLEAN_INVOICE, "file_path": None, "retry_count": 0, "audit_trail": []},
        config={"recursion_limit": 10},
    )
    print("Final Status:", clean_state["status"])
    for log in clean_state["audit_trail"]:
        print("  -", log)
    assert clean_state["status"] == "MATH_PASSED"
    assert clean_state["retry_count"] == 1

    print("\n================ BAD MATH INVOICE ================")
    bad_state = graph.invoke(
        {"raw_text": BAD_MATH_INVOICE, "file_path": None, "retry_count": 0, "audit_trail": []},
        config={"recursion_limit": 10},
    )
    print("Final Status:", bad_state["status"])
    for log in bad_state["audit_trail"]:
        print("  -", log)
    assert bad_state["status"] == "VENDOR_MATH_ERROR"
    assert bad_state["retry_count"] == 2

    print("\nALL PHASE 2 ASSERTIONS PASSED.")


if __name__ == "__main__":
    main()
