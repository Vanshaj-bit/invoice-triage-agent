from typing import Literal
from pydantic import BaseModel, Field


class LineItem(BaseModel):
    description: str = Field(..., description="Name or description of the item/service")
    quantity: float = Field(..., description="Quantity billed")
    unit_price: float = Field(..., description="Price per single unit before tax")
    line_total: float = Field(..., description="Total for this line (quantity * unit_price)")


class ExtractedInvoice(BaseModel):
    invoice_number: str = Field(..., description="Unique invoice ID/number")
    po_number: str | None = Field(None, description="Referenced Purchase Order number, if present")
    vendor_name: str = Field(..., description="Legal name of the supplier/vendor")
    vendor_gstin: str | None = Field(None, description="15-character Indian GSTIN, if present")
    invoice_date: str = Field(..., description="Invoice issue date in YYYY-MM-DD format")
    due_date: str | None = Field(None, description="Payment due date in YYYY-MM-DD format")
    currency: str = Field(default="INR", description="3-letter ISO currency code")
    line_items: list[LineItem] = Field(..., description="All itemized charges on the invoice")
    subtotal: float = Field(..., description="Sum of all line items before discount and tax")
    discount: float = Field(
        default=0.0,
        description=(
            "Explicitly printed invoice-level discount amount as a positive number. "
            "Return 0.0 if no discount line is printed; NEVER calculate one to balance totals."
        ),
    )
    tax_amount: float = Field(default=0.0, description="Total tax (CGST + SGST + IGST)")
    cgst_amount: float = Field(default=0.0, description="Central GST amount printed on the invoice (0.0 if absent)")
    sgst_amount: float = Field(default=0.0, description="State GST amount printed on the invoice (0.0 if absent)")
    igst_amount: float = Field(default=0.0, description="Integrated GST amount printed on the invoice (0.0 if absent)")
    buyer_state_code: str | None = Field(
        default=None,
        description="2-digit Indian GST state code for the buyer if printed, else null",
    )
    place_of_supply: str | None = Field(
        default=None,
        description="Place of supply state name or 2-digit GST state code if printed, else null",
    )
    vendor_bank_account: str | None = Field(
        default=None,
        description="Vendor bank account number printed for remittance, if present",
    )
    vendor_ifsc: str | None = Field(
        default=None,
        description="Vendor bank IFSC code printed for remittance, if present",
    )
    round_off: float = Field(
        default=0.0,
        description=(
            "Explicitly printed 'Round Off' / 'Rounding Adjustment' line near the total "
            "(positive or negative, e.g., -0.40 or +0.35; typically between -1.00 and +1.00). "
            "If absent and the printed grand total is rounded to the nearest whole rupee, leave round_off as 0.0. "
            "NEVER calculate or infer one to balance totals."
        ),
    )
    grand_total: float = Field(
        ...,
        description="Final payable amount (subtotal - discount + tax_amount + round_off)",
    )
    confidence_notes: str | None = Field(
        None, description="Any blurry text, ambiguity, or missing fields noticed during extraction"
    )


class MathVerificationResult(BaseModel):
    is_valid: bool
    discrepancies: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    computed_subtotal: float
    computed_grand_total: float


class POMatchResult(BaseModel):
    is_matched: bool
    po_found: bool
    grn_found: bool
    discrepancies: list[str] = Field(default_factory=list)


class DuplicateCheckResult(BaseModel):
    is_duplicate: bool
    match_type: str  # "NONE" | "EXACT_INVOICE_NUMBER" | "SEMANTIC_VECTOR_MATCH"
    matched_invoice_number: str | None = None
    similarity_score: float = 0.0
    details: str


class TaxComplianceResult(BaseModel):
    is_compliant: bool
    gstin_valid: bool | None = None
    tax_split_valid: bool | None = None
    vendor_state_code: str | None = None
    company_state_code: str
    discrepancies: list[str] = Field(default_factory=list)


class FraudSignalsResult(BaseModel):
    is_suspicious: bool
    risk_level: Literal["LOW", "MEDIUM", "HIGH"] = "LOW"
    split_invoice_detected: bool = False
    bank_change_detected: bool = False
    amount_anomaly_detected: bool = False
    rolling_72h_total: float = 0.0
    rolling_72h_count: int = 0
    historical_avg_total: float | None = None
    flags: list[str] = Field(default_factory=list)


class DocumentGrade(BaseModel):
    is_relevant: bool = Field(..., description="True if the policy chunk directly applies to this invoice")
    reason: str = Field(..., description="Brief explanation of why this chunk is or isn't relevant")


class IndexedDocumentGrade(DocumentGrade):
    doc_index: int = Field(..., description="0-based index of the policy chunk being graded")


class DocumentGradeBatch(BaseModel):
    grades: list[IndexedDocumentGrade] = Field(
        default_factory=list,
        description="Relevance grade for every provided policy chunk, keyed by doc_index",
    )


class PolicyCheckResult(BaseModel):
    is_compliant: bool = Field(..., description="True if the invoice complies with all retrieved company policies")
    requires_manager_approval: bool = Field(
        ..., description="True if the invoice amount or vendor rule requires human manager sign-off"
    )
    applied_policies: list[str] = Field(default_factory=list, description="Titles of policies used")
    violations: list[str] = Field(default_factory=list, description="Any policy violations or warnings")
    reasoning: str = Field(..., description="Concise summary of the compliance decision")
