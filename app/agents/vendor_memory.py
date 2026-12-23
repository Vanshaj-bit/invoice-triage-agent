from app.db.postgres import get_connection
from app.schemas.invoice import ExtractedInvoice


def _vendor_key(invoice: ExtractedInvoice) -> str:
    return (invoice.vendor_gstin or invoice.vendor_name).strip().upper()


def get_vendor_profile(invoice: ExtractedInvoice) -> dict:
    """Reads cross-thread long-term memory for this vendor."""
    key = _vendor_key(invoice)
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT * FROM vendor_memory WHERE vendor_key = %s", (key,))
            row = cur.fetchone()
    if not row:
        return {
            "vendor_key": key,
            "total_invoices": 0,
            "approved_count": 0,
            "dispute_count": 0,
            "trusted_bank_account": None,
            "trusted_ifsc": None,
            "avg_invoice_total": None,
            "is_high_risk": False,
        }

    data = dict(row)
    data["is_high_risk"] = data["dispute_count"] >= 2
    return data


def record_vendor_outcome(invoice: ExtractedInvoice, final_status: str, note: str = "") -> None:
    """Updates long-term vendor memory and safely records trusted bank details on approval.

    Bank account / IFSC updates follow a strict anti-BEC rule:
    - On AUTO_APPROVED: only populate if currently NULL/empty (never overwrite a trusted account automatically).
    - On HUMAN_APPROVED: update to the newly approved bank details if present on the invoice.
    - On DISPUTED/REJECTED: never touch trusted bank details.
    """
    key = _vendor_key(invoice)
    approved_inc = 1 if final_status in ("AUTO_APPROVED", "HUMAN_APPROVED") else 0
    dispute_inc = 1 if final_status in ("HUMAN_DISPUTED", "HUMAN_REJECTED") else 0

    incoming_acct = (invoice.vendor_bank_account or "").strip() or None
    incoming_ifsc = (invoice.vendor_ifsc or "").strip().upper() or None
    trust_new_acct = incoming_acct if approved_inc == 1 else None
    trust_new_ifsc = incoming_ifsc if approved_inc == 1 else None
    allow_overwrite = final_status == "HUMAN_APPROVED"

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO vendor_memory (
                    vendor_key, vendor_name, total_invoices, approved_count, dispute_count,
                    last_note, trusted_bank_account, trusted_ifsc, avg_invoice_total
                )
                VALUES (%s, %s, 1, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (vendor_key) DO UPDATE SET
                    total_invoices = vendor_memory.total_invoices + 1,
                    approved_count = vendor_memory.approved_count + EXCLUDED.approved_count,
                    dispute_count = vendor_memory.dispute_count + EXCLUDED.dispute_count,
                    last_note = EXCLUDED.last_note,
                    trusted_bank_account = CASE
                        WHEN %s::boolean AND EXCLUDED.trusted_bank_account IS NOT NULL THEN EXCLUDED.trusted_bank_account
                        WHEN vendor_memory.trusted_bank_account IS NULL THEN EXCLUDED.trusted_bank_account
                        ELSE vendor_memory.trusted_bank_account
                    END,
                    trusted_ifsc = CASE
                        WHEN %s::boolean AND EXCLUDED.trusted_ifsc IS NOT NULL THEN EXCLUDED.trusted_ifsc
                        WHEN vendor_memory.trusted_ifsc IS NULL THEN EXCLUDED.trusted_ifsc
                        ELSE vendor_memory.trusted_ifsc
                    END,
                    avg_invoice_total = CASE
                        WHEN vendor_memory.avg_invoice_total IS NULL THEN %s::numeric
                        ELSE ROUND(
                            ((vendor_memory.avg_invoice_total * vendor_memory.total_invoices) + %s::numeric)
                            / (vendor_memory.total_invoices + 1),
                            2
                        )
                    END,
                    updated_at = CURRENT_TIMESTAMP;
                """,
                (
                    key,
                    invoice.vendor_name,
                    approved_inc,
                    dispute_inc,
                    note,
                    trust_new_acct,
                    trust_new_ifsc,
                    invoice.grand_total,
                    allow_overwrite,
                    allow_overwrite,
                    invoice.grand_total,
                    invoice.grand_total,
                ),
            )
