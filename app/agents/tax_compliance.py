from decimal import Decimal
import os
import re

from app.schemas.invoice import ExtractedInvoice, TaxComplianceResult

GSTIN_ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
GSTIN_REGEX = re.compile(r"^[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z]$")
TAX_TOLERANCE = Decimal("0.05")


def compute_gstin_check_digit(first14: str) -> str:
    """Computes the Indian GSTIN Mod-36 check character for the first 14 characters."""
    if len(first14) != 14:
        raise ValueError(f"Expected 14 characters for Mod-36 check digit, got {len(first14)}")

    code_upper = first14.upper()
    total = 0
    for idx, ch in enumerate(code_upper):
        val = GSTIN_ALPHABET.find(ch)
        if val < 0:
            raise ValueError(f"Invalid GSTIN character '{ch}' at position {idx}")
        weight = 1 if idx % 2 == 0 else 2
        q, r = divmod(val * weight, 36)
        total += q + r

    check_val = (36 - (total % 36)) % 36
    return GSTIN_ALPHABET[check_val]


def validate_gstin(gstin: str) -> tuple[bool, str | None]:
    """Validates 15-char Indian GSTIN regex format AND Mod-36 check digit."""
    cleaned = gstin.strip().upper()
    if len(cleaned) != 15:
        return False, f"Invalid GSTIN length ({len(cleaned)} != 15): '{gstin}'."
    if not GSTIN_REGEX.match(cleaned):
        return False, f"Invalid GSTIN format: '{gstin}'."

    expected_check = compute_gstin_check_digit(cleaned[:14])
    if cleaned[14] != expected_check:
        return (
            False,
            f"Invalid GSTIN Mod-36 check digit for '{cleaned}': "
            f"expected '{expected_check}', got '{cleaned[14]}'.",
        )
    return True, None


def _to_decimal(val: float | int | str) -> Decimal:
    return Decimal(str(val))


def check_gst_compliance(
    invoice: ExtractedInvoice,
    company_state_code: str | None = None,
) -> TaxComplianceResult:
    """Deterministic Indian GSTIN Mod-36 + intra/inter-state tax-split validator."""
    buyer_state = (company_state_code or os.getenv("COMPANY_STATE_CODE", "05")).strip().zfill(2)
    discrepancies: list[str] = []
    gstin_valid: bool | None = None
    vendor_state_code: str | None = None

    if invoice.vendor_gstin:
        is_ok, err = validate_gstin(invoice.vendor_gstin)
        gstin_valid = is_ok
        if err:
            discrepancies.append(err)
        cleaned = invoice.vendor_gstin.strip().upper()
        if len(cleaned) >= 2 and cleaned[:2].isdigit():
            vendor_state_code = cleaned[:2]

    cgst = _to_decimal(invoice.cgst_amount)
    sgst = _to_decimal(invoice.sgst_amount)
    igst = _to_decimal(invoice.igst_amount)
    tax_total = _to_decimal(invoice.tax_amount)

    tax_split_valid: bool | None = None
    split_sum = cgst + sgst + igst

    if cgst < 0 or sgst < 0 or igst < 0:
        tax_split_valid = False
        discrepancies.append(
            f"Negative GST component detected (CGST={cgst}, SGST={sgst}, IGST={igst})."
        )

    if split_sum > Decimal("0"):
        if tax_split_valid is None:
            tax_split_valid = True

        if abs(split_sum - tax_total) > TAX_TOLERANCE:
            tax_split_valid = False
            discrepancies.append(
                f"GST split mismatch: CGST ({cgst}) + SGST ({sgst}) + IGST ({igst}) = {split_sum}, "
                f"but tax_amount states {tax_total}."
            )

        if abs(cgst - sgst) > TAX_TOLERANCE:
            tax_split_valid = False
            discrepancies.append(
                f"CGST/SGST imbalance: CGST ({cgst}) does not equal SGST ({sgst})."
            )

        if vendor_state_code is not None:
            is_intra_state = vendor_state_code == buyer_state
            if is_intra_state and igst > TAX_TOLERANCE:
                tax_split_valid = False
                discrepancies.append(
                    f"Intra-state GST error: vendor state ({vendor_state_code}) matches company state "
                    f"({buyer_state}), but IGST ({igst}) was charged instead of CGST+SGST."
                )
            elif not is_intra_state and (cgst > TAX_TOLERANCE or sgst > TAX_TOLERANCE):
                tax_split_valid = False
                discrepancies.append(
                    f"Inter-state GST error: vendor state ({vendor_state_code}) differs from company state "
                    f"({buyer_state}), but CGST ({cgst}) / SGST ({sgst}) was charged instead of IGST."
                )

    return TaxComplianceResult(
        is_compliant=len(discrepancies) == 0,
        gstin_valid=gstin_valid,
        tax_split_valid=tax_split_valid,
        vendor_state_code=vendor_state_code,
        company_state_code=buyer_state,
        discrepancies=discrepancies,
    )
