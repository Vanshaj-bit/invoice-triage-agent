import math
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from app.agents import extractor
from app.agents.extractor import extract_invoice, verify_invoice_math
from app.schemas.invoice import ExtractedInvoice, LineItem


def _make_invoice(**overrides) -> ExtractedInvoice:
    defaults = {
        "invoice_number": "INV-2026-0001",
        "po_number": "PO-1001",
        "vendor_name": "Sharma Packaging Solutions Pvt Ltd",
        "vendor_gstin": "05AABCS1429B1Z5",
        "invoice_date": "2026-12-18",
        "due_date": "2027-01-02",
        "currency": "INR",
        "line_items": [
            LineItem(description="Boxes", quantity=500, unit_price=30.0, line_total=15000.0),
            LineItem(description="Stretch Wrap", quantity=20, unit_price=500.0, line_total=10000.0),
        ],
        "subtotal": 25000.0,
        "discount": 0.0,
        "tax_amount": 4500.0,
        "round_off": 0.0,
        "grand_total": 29500.0,
    }
    defaults.update(overrides)
    return ExtractedInvoice(**defaults)


def test_clean_invoice_passes():
    result = verify_invoice_math(_make_invoice())
    assert result.is_valid is True
    assert result.discrepancies == []
    assert result.computed_subtotal == 25000.0
    assert result.computed_grand_total == 29500.0


def test_decimal_precision_avoids_float_drift():
    inv = _make_invoice(
        line_items=[
            LineItem(description="Item A", quantity=1, unit_price=0.1, line_total=0.1),
            LineItem(description="Item B", quantity=1, unit_price=0.2, line_total=0.2),
            LineItem(description="Item C", quantity=3, unit_price=19.99, line_total=59.97),
        ],
        subtotal=60.27,
        tax_amount=0.0,
        grand_total=60.27,
    )
    result = verify_invoice_math(inv, tolerance=0.0)
    assert result.is_valid is True
    assert result.computed_subtotal == 60.27
    assert result.computed_grand_total == 60.27


def test_line_item_mismatch_is_isolated():
    inv = _make_invoice(
        line_items=[
            LineItem(description="Boxes", quantity=10, unit_price=100.0, line_total=1200.0),
        ],
        subtotal=1200.0,
        tax_amount=0.0,
        grand_total=1200.0,
    )
    result = verify_invoice_math(inv)
    assert result.is_valid is False
    assert len(result.discrepancies) == 1
    assert "Line 1" in result.discrepancies[0]


def test_subtotal_mismatch():
    inv = _make_invoice(subtotal=26000.0, grand_total=30500.0)
    result = verify_invoice_math(inv)
    assert result.is_valid is False
    assert len(result.discrepancies) == 1
    assert "Subtotal mismatch" in result.discrepancies[0]
    assert result.computed_subtotal == 25000.0


def test_grand_total_mismatch():
    inv = _make_invoice(grand_total=31500.0)
    result = verify_invoice_math(inv)
    assert result.is_valid is False
    assert len(result.discrepancies) == 1
    assert "Grand total mismatch" in result.discrepancies[0]
    assert result.computed_grand_total == 29500.0


def test_discount_applied_correctly():
    inv = _make_invoice(
        subtotal=25000.0,
        discount=1000.0,
        tax_amount=4320.0,
        grand_total=28320.0,
    )
    result = verify_invoice_math(inv)
    assert result.is_valid is True
    assert result.computed_grand_total == 28320.0


def test_positive_and_negative_round_off():
    inv_pos = _make_invoice(
        line_items=[LineItem(description="Widget", quantity=1, unit_price=100.55, line_total=100.55)],
        subtotal=100.55,
        tax_amount=0.0,
        round_off=0.45,
        grand_total=101.0,
    )
    inv_neg = _make_invoice(
        line_items=[LineItem(description="Widget", quantity=1, unit_price=100.40, line_total=100.40)],
        subtotal=100.40,
        tax_amount=0.0,
        round_off=-0.40,
        grand_total=100.0,
    )
    assert verify_invoice_math(inv_pos).is_valid is True
    assert verify_invoice_math(inv_neg).is_valid is True


def test_excessive_round_off_is_flagged():
    inv = _make_invoice(round_off=2000.0, grand_total=31500.0)
    result = verify_invoice_math(inv)
    assert result.is_valid is False
    assert any("Suspicious round_off" in d for d in result.discrepancies)

    with pytest.raises(ValueError, match="max_round_off"):
        verify_invoice_math(_make_invoice(), max_round_off=-0.5)


@pytest.mark.parametrize(
    "tax_amount,grand_total,expected_valid,expected_adj",
    [
        (608.40, 3988.00, True, "-0.40"),
        (608.50, 3989.00, True, "+0.50"),
        (608.40, 3989.00, False, None),
        (608.40, 3988.20, False, None),
    ],
)
def test_implicit_inr_nearest_rupee_round_off(tax_amount, grand_total, expected_valid, expected_adj):
    inv = _make_invoice(
        currency="INR",
        line_items=[LineItem(description="Freight Tools", quantity=1, unit_price=3380.0, line_total=3380.0)],
        subtotal=3380.0,
        discount=0.0,
        tax_amount=tax_amount,
        round_off=0.0,
        grand_total=grand_total,
    )
    result = verify_invoice_math(inv)
    assert result.is_valid is expected_valid
    if expected_valid:
        assert any(expected_adj in n and "implicit INR" in n for n in result.notes)
    else:
        assert result.notes == []
        assert any("Grand total mismatch" in d for d in result.discrepancies)


def test_implicit_round_off_requires_inr_and_zero_explicit_round_off():
    inv_usd = _make_invoice(
        currency="USD",
        line_items=[LineItem(description="Freight Tools", quantity=1, unit_price=3380.0, line_total=3380.0)],
        subtotal=3380.0,
        tax_amount=608.40,
        round_off=0.0,
        grand_total=3988.00,
    )
    assert verify_invoice_math(inv_usd).is_valid is False

    inv_explicit_ro = _make_invoice(
        currency="INR",
        line_items=[LineItem(description="Freight Tools", quantity=1, unit_price=3380.0, line_total=3380.0)],
        subtotal=3380.0,
        tax_amount=608.40,
        round_off=0.10,
        grand_total=3988.00,
    )
    assert verify_invoice_math(inv_explicit_ro).is_valid is False


def test_tolerance_boundary_and_negative_tolerance():
    inv_within = _make_invoice(grand_total=29500.05)
    inv_outside = _make_invoice(grand_total=29500.06)
    assert verify_invoice_math(inv_within, tolerance=0.05).is_valid is True
    assert verify_invoice_math(inv_outside, tolerance=0.05).is_valid is False

    with pytest.raises(ValueError, match="tolerance"):
        verify_invoice_math(_make_invoice(), tolerance=-0.01)


def test_empty_line_items_fails_even_with_zero_totals():
    inv = _make_invoice(line_items=[], subtotal=0.0, tax_amount=0.0, grand_total=0.0)
    result = verify_invoice_math(inv)
    assert result.is_valid is False
    assert any("no line items" in d.lower() for d in result.discrepancies)


@pytest.mark.parametrize(
    "overrides,expected_text",
    [
        (
            {
                "line_items": [LineItem(description="Bad", quantity=-2, unit_price=10.0, line_total=-20.0)],
                "subtotal": -20.0,
                "grand_total": -20.0,
            },
            "negative quantity",
        ),
        (
            {
                "line_items": [LineItem(description="Bad", quantity=2, unit_price=-10.0, line_total=-20.0)],
                "subtotal": -20.0,
                "grand_total": -20.0,
            },
            "negative unit price",
        ),
        (
            {
                "line_items": [LineItem(description="Bad", quantity=1, unit_price=10.0, line_total=-10.0)],
                "subtotal": 10.0,
                "grand_total": 10.0,
            },
            "negative line total",
        ),
        ({"subtotal": -100.0}, "Negative subtotal"),
        ({"discount": -50.0}, "Negative discount"),
        ({"tax_amount": -10.0}, "Negative tax amount"),
        ({"grand_total": -100.0}, "Negative grand total"),
    ],
)
def test_negative_values_flagged(overrides, expected_text):
    result = verify_invoice_math(_make_invoice(**overrides))
    assert result.is_valid is False
    assert any(expected_text in d for d in result.discrepancies)


def test_non_finite_values_do_not_crash():
    inv = _make_invoice(grand_total=math.nan)
    result = verify_invoice_math(inv)
    assert result.is_valid is False
    assert any("non-finite" in d for d in result.discrepancies)


def test_extract_invoice_requires_text_or_file():
    with pytest.raises(ValueError, match="raw_text"):
        extract_invoice()
    with pytest.raises(ValueError, match="raw_text"):
        extract_invoice(raw_text="   ", file_path="  ")


def test_extract_invoice_rejects_invalid_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    missing = tmp_path / "does_not_exist.pdf"
    with pytest.raises(FileNotFoundError):
        extract_invoice(file_path=str(missing))

    directory = tmp_path / "subdir"
    directory.mkdir()
    with pytest.raises(ValueError, match="not a regular file"):
        extract_invoice(file_path=str(directory))

    empty_pdf = tmp_path / "empty.pdf"
    empty_pdf.write_bytes(b"")
    with pytest.raises(ValueError, match="empty"):
        extract_invoice(file_path=str(empty_pdf))

    unsupported = tmp_path / "notes.txt"
    unsupported.write_text("hello", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported invoice file type"):
        extract_invoice(file_path=str(unsupported))

    oversized = tmp_path / "huge.pdf"
    oversized.write_bytes(b"%PDF-1.4")
    monkeypatch.setattr(extractor, "MAX_FILE_BYTES", 4)
    with pytest.raises(ValueError, match="maximum inline size"):
        extract_invoice(file_path=str(oversized))


def test_extract_invoice_wraps_text_and_validates_pdf(tmp_path: Path):
    sample_pdf = tmp_path / "invoice.pdf"
    sample_pdf.write_bytes(b"%PDF-1.4 fake")

    expected = _make_invoice()
    fake_llm = MagicMock()
    fake_llm.invoke.return_value = expected

    with patch.object(extractor, "get_extractor_llm", return_value=fake_llm):
        result = extract_invoice(raw_text="INV 1", file_path=str(sample_pdf))

    assert result == expected
    messages = fake_llm.invoke.call_args[0][0]
    assert "untrusted data" in messages[0].content.lower()
    content_blocks = messages[1].content
    assert any("<invoice_document>" in b.get("text", "") for b in content_blocks)
    assert any(b.get("type") == "media" and b.get("mime_type") == "application/pdf" for b in content_blocks)


def test_extract_invoice_raises_on_unexpected_llm_output():
    fake_llm = MagicMock()
    fake_llm.invoke.return_value = None

    with patch.object(extractor, "get_extractor_llm", return_value=fake_llm):
        with pytest.raises(RuntimeError, match="Expected ExtractedInvoice"):
            extract_invoice(raw_text="INV 1")
