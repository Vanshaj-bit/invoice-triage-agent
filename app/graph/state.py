import operator
from typing import Annotated
from typing_extensions import TypedDict

from app.schemas.invoice import (
    DuplicateCheckResult,
    ExtractedInvoice,
    FraudSignalsResult,
    MathVerificationResult,
    PolicyCheckResult,
    POMatchResult,
    TaxComplianceResult,
)


class InvoiceGraphState(TypedDict):
    raw_text: str | None
    file_path: str | None
    thread_id: str | None
    content_hash: str | None

    extracted_invoice: ExtractedInvoice | None
    math_check: MathVerificationResult | None
    po_match: POMatchResult | None
    duplicate_check: DuplicateCheckResult | None
    policy_check: PolicyCheckResult | None
    tax_compliance: TaxComplianceResult | None
    fraud_signals: FraudSignalsResult | None

    security_flags: Annotated[list[str], operator.add]
    llm_calls: Annotated[int, operator.add]
    retry_count: int
    status: str
    human_decision: str | None  # "APPROVE" | "REJECT" | "DISPUTE"
    human_notes: str | None
    audit_trail: Annotated[list[str], operator.add]
