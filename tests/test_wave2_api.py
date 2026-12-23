from datetime import datetime
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from app import main as app_main
from app.schemas.invoice import ExtractedInvoice, LineItem


def _fake_snapshot(values: dict, *, checkpoint_id: str = "cp-1", next_nodes=(), interrupts=()):
    snap = MagicMock()
    snap.values = values
    snap.next = next_nodes
    snap.created_at = "2026-12-23T06:00:00Z"
    snap.metadata = {"source": "loop"}
    snap.config = {"configurable": {"checkpoint_id": checkpoint_id}}
    if interrupts:
        task = MagicMock()
        task.interrupts = [MagicMock(value=p) for p in interrupts]
        snap.tasks = [task]
    else:
        snap.tasks = []
    return snap


def test_metrics_summary_empty_and_populated():
    fake_cur = MagicMock()
    fake_cur.fetchall.return_value = [
        {"status": "AUTO_APPROVED", "total_latency_ms": 8000.0, "llm_calls": 3, "anomalies_detected": []},
        {"status": "POTENTIAL_DUPLICATE", "total_latency_ms": 12000.0, "llm_calls": 3, "anomalies_detected": ["SEMANTIC_VECTOR_MATCH"]},
    ]
    fake_conn = MagicMock()
    fake_conn.cursor.return_value.__enter__.return_value = fake_cur
    fake_conn.__enter__.return_value = fake_conn

    with patch.object(app_main, "get_connection", return_value=fake_conn):
        summary = app_main.get_metrics_summary()

    assert summary["total_processed"] == 2
    assert summary["auto_approved_pct"] == 50.0
    assert summary["fraud_or_duplicates_caught"] == 1
    assert summary["avg_latency_ms"] == 10000.0
    assert summary["avg_llm_calls"] == 3.0


def test_history_and_export_endpoints():
    inv = ExtractedInvoice(
        invoice_number="INV-42",
        po_number="PO-4410",
        vendor_name="Sharma Packaging",
        vendor_gstin="05AABCS1429B1Z0",
        invoice_date="2026-12-18",
        line_items=[LineItem(description="Boxes", quantity=10, unit_price=100.0, line_total=1000.0)],
        subtotal=1000.0,
        tax_amount=180.0,
        cgst_amount=90.0,
        sgst_amount=90.0,
        grand_total=1180.0,
    )
    snap_final = _fake_snapshot(
        {"status": "AUTO_APPROVED", "extracted_invoice": inv, "audit_trail": ["a", "b"], "llm_calls": 3},
        checkpoint_id="cp-2",
        next_nodes=(),
    )
    snap_start = _fake_snapshot(
        {"status": "EXTRACTED", "extracted_invoice": inv, "audit_trail": ["a"], "llm_calls": 1},
        checkpoint_id="cp-1",
        next_nodes=("verify_math",),
    )

    fake_graph = MagicMock()
    fake_graph.get_state.return_value = snap_final
    fake_graph.get_state_history.return_value = [snap_final, snap_start]

    fake_cur = MagicMock()
    fake_cur.fetchall.return_value = [
        {
            "idempotency_key": "t-1:queue_erp_payment",
            "tool_name": "queue_erp_payment",
            "payload": {"amount": 1180.0},
            "result": "ERP_PAYMENT_QUEUED: INV-42",
            "created_at": datetime(2026, 12, 23, 6, 0, 0),
        }
    ]
    fake_conn = MagicMock()
    fake_conn.cursor.return_value.__enter__.return_value = fake_cur
    fake_conn.__enter__.return_value = fake_conn

    with (
        patch.object(app_main, "init_db"),
        patch.object(app_main, "ConnectionPool"),
        patch.object(app_main, "PostgresSaver"),
        patch.object(app_main, "build_invoice_graph", return_value=fake_graph),
        patch.object(app_main, "get_connection", return_value=fake_conn),
    ):
        with TestClient(app_main.app) as c:
            rh = c.get("/invoices/t-1/history")
            assert rh.status_code == 200
            hdata = rh.json()
            assert hdata["checkpoint_count"] == 2
            assert hdata["checkpoints"][1]["changed_keys"] == ["audit_trail", "llm_calls", "status"]

            rm = c.get("/invoices/t-1/export?format=md")
            assert rm.status_code == 200
            assert "Compliance Audit Packet" in rm.text
            assert "ERP_PAYMENT_QUEUED" in rm.text

            rj = c.get("/invoices/t-1/export?format=json")
            assert rj.status_code == 200
            assert rj.json()["mcp_action_ledger"][0]["tool_name"] == "queue_erp_payment"


def test_triage_stream_and_deduplication():
    snap = _fake_snapshot({"status": "AUTO_APPROVED", "audit_trail": ["ok"], "llm_calls": 3})
    fake_graph = MagicMock()
    fake_graph.stream.return_value = iter([{"extract": {"status": "EXTRACTED"}}, {"finalize": {"status": "AUTO_APPROVED"}}])
    fake_graph.get_state.return_value = snap

    with (
        patch.object(app_main, "init_db"),
        patch.object(app_main, "ConnectionPool"),
        patch.object(app_main, "PostgresSaver"),
        patch.object(app_main, "build_invoice_graph", return_value=fake_graph),
        patch.object(app_main, "_lookup_submission", side_effect=[None, "existing-tid"]),
        patch.object(app_main, "_record_run_metrics"),
        patch.object(app_main, "_record_submission"),
    ):
        with TestClient(app_main.app) as c:
            rs = c.post("/invoices/triage-stream", json={"raw_text": "TAX INVOICE TEST DATA 12345"})
            assert rs.status_code == 200
            assert "text/event-stream" in rs.headers["content-type"]
            assert "event: node" in rs.text
            assert "event: complete" in rs.text

            # Second call with same text returns deduplicated cached thread
            rd = c.post("/invoices/triage", json={"raw_text": "TAX INVOICE TEST DATA 12345"})
            assert rd.status_code == 200
            assert rd.json()["deduplicated"] is True
            assert rd.json()["thread_id"] == "existing-tid"
