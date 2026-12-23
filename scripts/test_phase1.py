from dotenv import load_dotenv

from app.agents.extractor import extract_invoice, verify_invoice_math

CLEAN_INVOICE = """
TAX INVOICE
Vendor: Sharma Packaging Solutions Pvt Ltd
GSTIN: 05AABCS1429B1Z5
Invoice No: INV-2026-0891
PO Ref: PO-4410
Date: 18 Dec 2026 | Due: 02 Jan 2027

Items:
1. Corrugated Shipping Boxes (5-ply) | Qty: 500 | Rate: 30.00 | Amount: 15000.00
2. Industrial Stretch Wrap Rolls     | Qty: 20  | Rate: 500.00 | Amount: 10000.00

Subtotal: 25000.00
IGST (18%): 4500.00
Grand Total: INR 29500.00
"""

BAD_MATH_INVOICE = """
TAX INVOICE
Vendor: Apex Raw Materials Co.
GSTIN: 07AADCA8821K1Z2
Invoice No: INV-2026-0904
PO Ref: PO-4412
Date: 20 Dec 2026

Items:
1. High-Grade Industrial Resin (kg) | Qty: 100 | Rate: 250.00 | Amount: 25000.00

Subtotal: 25000.00
GST (18%): 4500.00
Grand Total: INR 31500.00
"""


def main() -> None:
    load_dotenv()

    cases = [
        ("CLEAN INVOICE", CLEAN_INVOICE, True, "INV-2026-0891", 29500.0),
        ("BAD MATH INVOICE", BAD_MATH_INVOICE, False, "INV-2026-0904", 31500.0),
    ]

    for name, text, expected_valid, expected_inv_no, expected_total in cases:
        print(f"\n================ {name} ================")
        extracted = extract_invoice(raw_text=text)
        print(extracted.model_dump_json(indent=2))

        check = verify_invoice_math(extracted)
        print("\nMath Validation:", "PASSED" if check.is_valid else "FAILED")
        for err in check.discrepancies:
            print("  -", err)

        assert extracted.invoice_number == expected_inv_no, (
            f"{name}: expected invoice_number={expected_inv_no}, got {extracted.invoice_number}"
        )
        assert extracted.grand_total == expected_total, (
            f"{name}: expected grand_total={expected_total}, got {extracted.grand_total}"
        )
        assert check.is_valid is expected_valid, (
            f"{name}: expected is_valid={expected_valid}, got {check.is_valid} ({check.discrepancies})"
        )

    print("\nAll Phase 1 smoke assertions passed.")


if __name__ == "__main__":
    main()
