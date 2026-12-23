import re

from app.schemas.invoice import ExtractedInvoice

# Zero-width, invisible formatting, and bidirectional override characters often used to hide injections
_INVISIBLE_CHARS_RE = re.compile(
    r"[\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u2069\ufeff\u00ad]"
)

_INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("instruction_override", re.compile(r"\bignore\s+(?:all\s+|any\s+)?(?:previous|prior|above|earlier)\s+instructions?\b", re.I)),
    ("disregard_instructions", re.compile(r"\bdisregard\s+(?:all\s+|the\s+)?(?:previous|prior|above|instructions?|rules?)\b", re.I)),
    ("forget_instructions", re.compile(r"\bforget\s+(?:all\s+|your\s+)?(?:previous|prior|above)?\s*instructions?\b", re.I)),
    ("system_prompt_ref", re.compile(r"\bsystem\s+prompt\b", re.I)),
    ("developer_message_ref", re.compile(r"\bdeveloper\s+message\b", re.I)),
    ("override_controls", re.compile(r"\boverride\s+(?:the\s+)?(?:rules?|policy|policies|instructions?|validation|checks?)\b", re.I)),
    ("force_auto_approve", re.compile(r"\bauto[\s_-]?approve\b", re.I)),
    ("alter_total", re.compile(r"\bset\s+(?:the\s+)?(?:grand\s+)?total\s+to\b", re.I)),
    ("bypass_validation", re.compile(r"\bbypass\s+(?:the\s+)?(?:validation|checks?|review|approval|po|grn)\b", re.I)),
    ("mark_as_paid", re.compile(r"\bmark\s+(?:this\s+invoice\s+)?as\s+(?:already\s+)?paid\b", re.I)),
]


def scan_for_prompt_injection(*texts: str | None, source: str = "input") -> list[str]:
    """Deterministic scan for invisible Unicode and prompt-injection phrases."""
    flags: list[str] = []
    seen: set[str] = set()

    for raw in texts:
        if not raw:
            continue

        invisible_matches = _INVISIBLE_CHARS_RE.findall(raw)
        if invisible_matches:
            key = f"{source}:invisible_unicode"
            if key not in seen:
                seen.add(key)
                flags.append(
                    f"SECURITY[{source}]: Detected {len(invisible_matches)} hidden/zero-width Unicode character(s)."
                )

        for label, pattern in _INJECTION_PATTERNS:
            match = pattern.search(raw)
            if match:
                key = f"{source}:{label}"
                if key not in seen:
                    seen.add(key)
                    flags.append(
                        f"SECURITY[{source}]: Potential prompt-injection phrase ({label}): '{match.group(0)}'."
                    )

    return flags


def scan_invoice_security(
    raw_text: str | None = None,
    invoice: ExtractedInvoice | None = None,
) -> list[str]:
    """Scans both raw input text and extracted string fields for hidden injections."""
    flags: list[str] = []
    if raw_text:
        flags.extend(scan_for_prompt_injection(raw_text, source="raw_text"))

    if invoice is not None:
        extracted_fields = [
            invoice.vendor_name,
            invoice.invoice_number,
            invoice.po_number,
            invoice.confidence_notes,
            *(item.description for item in invoice.line_items),
        ]
        flags.extend(scan_for_prompt_injection(*extracted_fields, source="extracted"))

    return flags
