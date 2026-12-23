from datetime import date
from decimal import Decimal
import json
import math
import statistics

from app.agents.duplicate_detector import build_invoice_fingerprint, embed_invoice
from app.agents.vendor_memory import get_vendor_profile
from app.db.postgres import get_connection
from app.schemas.invoice import ExtractedInvoice, FraudSignalsResult

SPLIT_THRESHOLD = Decimal("50000.00")
ZSCORE_THRESHOLD = 2.0
DRIFT_RATIO_THRESHOLD = 1.30  # > 30% above mean when historical stddev is near 0
MIN_HISTORY_FOR_ANOMALY = 3


def _parse_iso_date(raw_date: str | None) -> date | None:
    if not raw_date:
        return None
    try:
        return date.fromisoformat(raw_date.strip())
    except ValueError:
        return None


def _normalize_bank_value(val: str | None) -> str | None:
    if not val:
        return None
    cleaned = "".join(ch for ch in val.strip().upper() if ch.isalnum())
    return cleaned or None


def detect_split_invoice(
    invoice_total: float,
    recent_totals: list[float],
    threshold: Decimal = SPLIT_THRESHOLD,
) -> tuple[bool, Decimal, int]:
    """Pure check: flags threshold evasion (smurfing) across a rolling 72-hour window."""
    inv_dec = Decimal(str(invoice_total))
    prior_sum = sum((Decimal(str(t)) for t in recent_totals), Decimal("0"))
    rolling_total = (prior_sum + inv_dec).quantize(Decimal("0.01"))
    rolling_count = len(recent_totals) + 1
    detected = (
        inv_dec <= threshold
        and rolling_count >= 2
        and rolling_total > threshold
    )
    return detected, rolling_total, rolling_count


def detect_bank_change(
    incoming_account: str | None,
    incoming_ifsc: str | None,
    trusted_account: str | None,
    trusted_ifsc: str | None,
) -> list[str]:
    """Pure check: flags Business Email Compromise (BEC) bank account or IFSC changes."""
    flags: list[str] = []
    inc_acct = _normalize_bank_value(incoming_account)
    tru_acct = _normalize_bank_value(trusted_account)
    if tru_acct and inc_acct and inc_acct != tru_acct:
        flags.append(
            f"BEC ALERT: Vendor bank account changed from trusted '{trusted_account}' "
            f"to '{incoming_account}'."
        )

    inc_ifsc = _normalize_bank_value(incoming_ifsc)
    tru_ifsc = _normalize_bank_value(trusted_ifsc)
    if tru_ifsc and inc_ifsc and inc_ifsc != tru_ifsc:
        flags.append(
            f"BEC ALERT: Vendor IFSC changed from trusted '{trusted_ifsc}' "
            f"to '{incoming_ifsc}'."
        )
    return flags


def detect_amount_anomaly(
    invoice_total: float,
    historical_totals: list[float],
) -> tuple[bool, float | None, str | None]:
    """Pure check: flags amount drift using Z-score (>2.0σ) or >30% mean drift when σ≈0."""
    if len(historical_totals) < MIN_HISTORY_FOR_ANOMALY:
        return False, None, None

    mean = statistics.mean(historical_totals)
    stddev = statistics.pstdev(historical_totals)

    if stddev > 0.01:
        z_score = abs(invoice_total - mean) / stddev
        if z_score > ZSCORE_THRESHOLD:
            return (
                True,
                round(mean, 2),
                f"Amount anomaly: total ({invoice_total:.2f}) is {z_score:.2f}σ from "
                f"vendor mean ({mean:.2f}, n={len(historical_totals)}).",
            )
    elif mean > 0 and invoice_total > mean * DRIFT_RATIO_THRESHOLD:
        pct = ((invoice_total - mean) / mean) * 100.0
        return (
            True,
            round(mean, 2),
            f"Amount anomaly: total ({invoice_total:.2f}) is +{pct:.1f}% above "
            f"stable vendor mean ({mean:.2f}, n={len(historical_totals)}).",
        )

    return False, round(mean, 2), None


def evaluate_fraud_signals(invoice: ExtractedInvoice) -> FraudSignalsResult:
    """Evaluates split-invoice smurfing, BEC bank changes, and historical amount drift."""
    profile = get_vendor_profile(invoice)
    flags: list[str] = []

    # 1. BEC / Bank-detail change check against vendor_memory
    bank_flags = detect_bank_change(
        invoice.vendor_bank_account,
        invoice.vendor_ifsc,
        profile.get("trusted_bank_account"),
        profile.get("trusted_ifsc"),
    )
    bank_change_detected = len(bank_flags) > 0
    flags.extend(bank_flags)

    # 2. Fetch rolling 72-hour window + full vendor history from processed_invoices
    inv_date = _parse_iso_date(invoice.invoice_date)
    recent_totals: list[float] = []
    historical_totals: list[float] = []

    with get_connection() as conn:
        with conn.cursor() as cur:
            # Rolling 72h window using invoice_date when available, else created_at
            cur.execute(
                """
                SELECT grand_total
                FROM processed_invoices
                WHERE (
                    (%s::text IS NOT NULL AND vendor_gstin = %s::text)
                    OR (%s::text IS NULL AND UPPER(vendor_name) = UPPER(%s::text))
                )
                  AND (
                      (invoice_date IS NOT NULL AND %s::date IS NOT NULL
                       AND invoice_date >= (%s::date - INTERVAL '3 days')
                       AND invoice_date <= (%s::date + INTERVAL '3 days'))
                      OR (invoice_date IS NULL
                          AND created_at >= (CURRENT_TIMESTAMP - INTERVAL '72 hours'))
                  );
                """,
                (
                    invoice.vendor_gstin,
                    invoice.vendor_gstin,
                    invoice.vendor_gstin,
                    invoice.vendor_name,
                    inv_date,
                    inv_date,
                    inv_date,
                ),
            )
            recent_totals = [float(r["grand_total"]) for r in cur.fetchall()]

            cur.execute(
                """
                SELECT grand_total
                FROM processed_invoices
                WHERE (
                    (%s::text IS NOT NULL AND vendor_gstin = %s::text)
                    OR (%s::text IS NULL AND UPPER(vendor_name) = UPPER(%s::text))
                );
                """,
                (
                    invoice.vendor_gstin,
                    invoice.vendor_gstin,
                    invoice.vendor_gstin,
                    invoice.vendor_name,
                ),
            )
            historical_totals = [float(r["grand_total"]) for r in cur.fetchall()]

    split_detected, rolling_total, rolling_count = detect_split_invoice(
        invoice.grand_total,
        recent_totals,
    )
    if split_detected:
        flags.append(
            f"SPLIT-INVOICE (SMURFING) ALERT: {rolling_count} invoices within 72h total "
            f"INR {rolling_total:.2f} (> {SPLIT_THRESHOLD:.2f}), while individual bill is "
            f"INR {invoice.grand_total:.2f}."
        )

    # 3. Amount anomaly (Z-score / drift)
    anomaly_detected, avg_total, anomaly_msg = detect_amount_anomaly(
        invoice.grand_total,
        historical_totals,
    )
    if anomaly_detected and anomaly_msg:
        flags.append(anomaly_msg)

    if bank_change_detected or split_detected:
        risk_level = "HIGH"
    elif anomaly_detected:
        risk_level = "MEDIUM"
    else:
        risk_level = "LOW"

    return FraudSignalsResult(
        is_suspicious=len(flags) > 0,
        risk_level=risk_level,
        split_invoice_detected=split_detected,
        bank_change_detected=bank_change_detected,
        amount_anomaly_detected=anomaly_detected,
        rolling_72h_total=float(rolling_total),
        rolling_72h_count=rolling_count,
        historical_avg_total=avg_total,
        flags=flags,
    )


def insert_processed_invoice(
    invoice: ExtractedInvoice,
    thread_id: str | None = None,
    content_hash: str | None = None,
) -> bool:
    """Idempotently stores an approved invoice in processed_invoices for future checks."""
    with get_connection() as conn:
        with conn.cursor() as cur:
            if thread_id:
                cur.execute(
                    "SELECT 1 FROM processed_invoices WHERE thread_id = %s LIMIT 1",
                    (thread_id,),
                )
                if cur.fetchone():
                    return False

            summary = build_invoice_fingerprint(invoice)
            vec = embed_invoice(invoice)
            inv_date = _parse_iso_date(invoice.invoice_date)
            items_json = json.dumps([item.model_dump() for item in invoice.line_items])
            cur.execute(
                """
                INSERT INTO processed_invoices (
                    invoice_number, vendor_gstin, vendor_name, grand_total,
                    summary_text, embedding, invoice_date, content_hash, thread_id, line_items
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    invoice.invoice_number,
                    invoice.vendor_gstin,
                    invoice.vendor_name,
                    invoice.grand_total,
                    summary,
                    vec,
                    inv_date,
                    content_hash,
                    thread_id,
                    items_json,
                ),
            )
            return True
