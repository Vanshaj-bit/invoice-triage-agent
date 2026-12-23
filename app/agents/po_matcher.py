from decimal import Decimal
from difflib import SequenceMatcher
import re

from app.db.postgres import get_connection
from app.schemas.invoice import ExtractedInvoice, POMatchResult

AUTO_MATCH_THRESHOLD = 0.75
AMBIGUOUS_MATCH_THRESHOLD = 0.55
PRICE_DRIFT_TOLERANCE = Decimal("0.02")  # 2%

_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]")
_ALPHA_DIGIT_RE = re.compile(r"([a-z])([0-9])")
_DIGIT_ALPHA_RE = re.compile(r"([0-9])([a-z])")
_STOPWORDS = frozenset({"the", "and", "for", "with", "of", "in", "per", "nos", "pcs"})


def _normalize_text(text: str) -> str:
    cleaned = _NON_ALNUM_RE.sub(" ", text.lower())
    cleaned = _ALPHA_DIGIT_RE.sub(r"\1 \2", cleaned)
    cleaned = _DIGIT_ALPHA_RE.sub(r"\1 \2", cleaned)
    return " ".join(cleaned.split())


def _tokenize(text: str) -> set[str]:
    tokens = _normalize_text(text).split()
    filtered = {t for t in tokens if t not in _STOPWORDS}
    return filtered or set(tokens)


def item_similarity_score(desc_a: str, desc_b: str) -> float:
    """Pure-stdlib hybrid similarity: 0.5 * token Jaccard + 0.5 * SequenceMatcher ratio."""
    norm_a = _normalize_text(desc_a)
    norm_b = _normalize_text(desc_b)
    if norm_a == norm_b:
        return 1.0

    toks_a = _tokenize(desc_a)
    toks_b = _tokenize(desc_b)
    union = toks_a | toks_b
    jaccard = (len(toks_a & toks_b) / len(union)) if union else 0.0
    seq_ratio = SequenceMatcher(None, norm_a, norm_b).ratio()
    return round(0.5 * jaccard + 0.5 * seq_ratio, 4)


def best_fuzzy_match(target: str, candidates: list[dict]) -> tuple[dict | None, float]:
    """Returns the highest-scoring candidate dict (by 'description') and its similarity score."""
    best_item = None
    best_score = 0.0
    for cand in candidates:
        score = item_similarity_score(target, cand["description"])
        if score > best_score:
            best_score = score
            best_item = cand
    return best_item, best_score


def run_three_way_match(invoice: ExtractedInvoice) -> POMatchResult:
    """Deterministic 3-Way Match: compares Invoice vs. PO vs. GRN with fuzzy line-item matching."""
    if not invoice.po_number:
        return POMatchResult(
            is_matched=False,
            po_found=False,
            grn_found=False,
            discrepancies=["Invoice does not reference any Purchase Order (PO) number."],
        )

    discrepancies: list[str] = []

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT * FROM purchase_orders WHERE po_number = %s", (invoice.po_number,))
            po = cur.fetchone()

            if not po:
                return POMatchResult(
                    is_matched=False,
                    po_found=False,
                    grn_found=False,
                    discrepancies=[f"PO '{invoice.po_number}' not found in ERP database."],
                )

            cur.execute("SELECT * FROM goods_receipts WHERE po_number = %s", (invoice.po_number,))
            grn = cur.fetchone()

    # 1. Check GSTIN match
    if invoice.vendor_gstin and invoice.vendor_gstin != po["vendor_gstin"]:
        discrepancies.append(
            f"Vendor GSTIN mismatch: PO has {po['vendor_gstin']}, invoice has {invoice.vendor_gstin}."
        )

    # 2. Check Subtotal vs PO Expected Subtotal
    inv_subtotal = Decimal(str(invoice.subtotal))
    po_subtotal = Decimal(str(po["expected_subtotal"]))
    if abs(inv_subtotal - po_subtotal) > Decimal("1.00"):
        discrepancies.append(
            f"Subtotal mismatch vs PO: PO expected {po_subtotal}, invoice billed {inv_subtotal}."
        )

    # 3. Check PO Unit Price drift (> 2%) via fuzzy line-item matching
    po_items = po.get("items") or []
    for inv_item in invoice.line_items:
        matched_po, po_score = best_fuzzy_match(inv_item.description, po_items)
        if matched_po and po_score >= AUTO_MATCH_THRESHOLD and matched_po.get("unit_price") is not None:
            po_price = Decimal(str(matched_po["unit_price"]))
            inv_price = Decimal(str(inv_item.unit_price))
            if po_price > Decimal("0"):
                drift = abs(inv_price - po_price) / po_price
                if drift > PRICE_DRIFT_TOLERANCE:
                    discrepancies.append(
                        f"Unit price drift for '{inv_item.description}' (matched PO item "
                        f"'{matched_po['description']}', score={po_score:.2f}): "
                        f"PO rate {po_price}, invoice rate {inv_price} ({drift * 100:.1f}% drift > 2%)."
                    )

    # 4. Check Goods Receipt Note (GRN) quantities with hybrid fuzzy matching
    if not grn:
        discrepancies.append(f"No Goods Receipt Note (GRN) recorded yet for PO '{invoice.po_number}'.")
        return POMatchResult(is_matched=False, po_found=True, grn_found=False, discrepancies=discrepancies)

    grn_items = grn.get("received_items") or []
    for inv_item in invoice.line_items:
        matched_grn, score = best_fuzzy_match(inv_item.description, grn_items)
        if matched_grn is None or score < AMBIGUOUS_MATCH_THRESHOLD:
            discrepancies.append(
                f"Item '{inv_item.description}' was not found on GRN {grn['grn_number']} "
                f"(best similarity={score:.2f})."
            )
        elif score < AUTO_MATCH_THRESHOLD:
            discrepancies.append(
                f"Ambiguous line-item match for '{inv_item.description}' vs GRN item "
                f"'{matched_grn['description']}' (similarity={score:.2f}); human verification required."
            )
        elif inv_item.quantity > matched_grn["quantity"]:
            discrepancies.append(
                f"Overbilled quantity for '{inv_item.description}': "
                f"Invoice bills {inv_item.quantity}, but warehouse GRN only received {matched_grn['quantity']}."
            )

    return POMatchResult(
        is_matched=len(discrepancies) == 0,
        po_found=True,
        grn_found=True,
        discrepancies=discrepancies,
    )
