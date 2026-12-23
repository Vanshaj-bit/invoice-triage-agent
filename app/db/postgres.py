import os
from contextlib import contextmanager
import psycopg
from psycopg.rows import dict_row
from pgvector.psycopg import register_vector


def get_db_url() -> str:
    user = os.getenv("POSTGRES_USER", "admin")
    password = os.getenv("POSTGRES_PASSWORD", "password123")
    db = os.getenv("POSTGRES_DB", "invoice_triage")
    host = os.getenv("POSTGRES_HOST", "127.0.0.1")
    port = os.getenv("POSTGRES_PORT", "5432")
    return f"postgresql://{user}:{password}@{host}:{port}/{db}"


@contextmanager
def get_connection():
    conn = psycopg.connect(get_db_url(), row_factory=dict_row)
    try:
        register_vector(conn)
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db():
    """Creates pgvector extension, core AP tables, migrations, and indexes (idempotent)."""
    with psycopg.connect(get_db_url()) as conn:
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")

            cur.execute("""
                CREATE TABLE IF NOT EXISTS purchase_orders (
                    po_number TEXT PRIMARY KEY,
                    vendor_name TEXT NOT NULL,
                    vendor_gstin TEXT NOT NULL,
                    expected_subtotal NUMERIC(12, 2) NOT NULL,
                    items JSONB NOT NULL
                );
            """)

            cur.execute("""
                CREATE TABLE IF NOT EXISTS goods_receipts (
                    grn_number TEXT PRIMARY KEY,
                    po_number TEXT REFERENCES purchase_orders(po_number),
                    received_items JSONB NOT NULL,
                    received_date DATE NOT NULL
                );
            """)

            cur.execute("""
                CREATE TABLE IF NOT EXISTS processed_invoices (
                    id SERIAL PRIMARY KEY,
                    invoice_number TEXT NOT NULL,
                    vendor_gstin TEXT,
                    vendor_name TEXT NOT NULL,
                    grand_total NUMERIC(12, 2) NOT NULL,
                    summary_text TEXT NOT NULL,
                    embedding vector(768) NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)
            cur.execute("ALTER TABLE processed_invoices ADD COLUMN IF NOT EXISTS invoice_date DATE;")
            cur.execute("ALTER TABLE processed_invoices ADD COLUMN IF NOT EXISTS content_hash TEXT;")
            cur.execute("ALTER TABLE processed_invoices ADD COLUMN IF NOT EXISTS thread_id TEXT;")
            cur.execute("ALTER TABLE processed_invoices ADD COLUMN IF NOT EXISTS line_items JSONB;")
            cur.execute("""
                ALTER TABLE processed_invoices
                ADD COLUMN IF NOT EXISTS search_tsv tsvector
                GENERATED ALWAYS AS (to_tsvector('english', coalesce(summary_text, ''))) STORED;
            """)

            cur.execute("""
                CREATE TABLE IF NOT EXISTS policy_documents (
                    id SERIAL PRIMARY KEY,
                    doc_title TEXT NOT NULL,
                    category TEXT NOT NULL,
                    content TEXT NOT NULL,
                    embedding vector(768) NOT NULL
                );
            """)
            cur.execute("""
                ALTER TABLE policy_documents
                ADD COLUMN IF NOT EXISTS search_tsv tsvector
                GENERATED ALWAYS AS (
                    to_tsvector('english', coalesce(doc_title, '') || ' ' || coalesce(content, ''))
                ) STORED;
            """)

            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_processed_invoices_embedding_hnsw
                ON processed_invoices USING hnsw (embedding vector_cosine_ops);
            """)
            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_processed_invoices_tsv
                ON processed_invoices USING gin (search_tsv);
            """)
            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_policy_documents_embedding_hnsw
                ON policy_documents USING hnsw (embedding vector_cosine_ops);
            """)
            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_policy_documents_tsv
                ON policy_documents USING gin (search_tsv);
            """)

            cur.execute("""
                CREATE TABLE IF NOT EXISTS vendor_memory (
                    vendor_key TEXT PRIMARY KEY,
                    vendor_name TEXT NOT NULL,
                    total_invoices INT DEFAULT 0,
                    approved_count INT DEFAULT 0,
                    dispute_count INT DEFAULT 0,
                    last_note TEXT,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)
            cur.execute("ALTER TABLE vendor_memory ADD COLUMN IF NOT EXISTS trusted_bank_account TEXT;")
            cur.execute("ALTER TABLE vendor_memory ADD COLUMN IF NOT EXISTS trusted_ifsc TEXT;")
            cur.execute("ALTER TABLE vendor_memory ADD COLUMN IF NOT EXISTS avg_invoice_total NUMERIC(12, 2);")

            cur.execute("""
                CREATE TABLE IF NOT EXISTS mcp_action_ledger (
                    idempotency_key TEXT PRIMARY KEY,
                    thread_id TEXT,
                    tool_name TEXT NOT NULL,
                    payload JSONB NOT NULL,
                    result TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)

            cur.execute("""
                CREATE TABLE IF NOT EXISTS invoice_submissions (
                    content_hash TEXT PRIMARY KEY,
                    thread_id TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)

            cur.execute("""
                CREATE TABLE IF NOT EXISTS run_metrics (
                    id SERIAL PRIMARY KEY,
                    thread_id TEXT NOT NULL,
                    status TEXT,
                    total_latency_ms FLOAT NOT NULL,
                    node_latencies_ms JSONB NOT NULL DEFAULT '{}'::jsonb,
                    llm_calls INT NOT NULL DEFAULT 0,
                    retry_count INT NOT NULL DEFAULT 0,
                    estimated_cost_usd NUMERIC(10, 6) NOT NULL DEFAULT 0,
                    anomalies_detected JSONB NOT NULL DEFAULT '[]'::jsonb,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)
            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_run_metrics_thread_id
                ON run_metrics (thread_id);
            """)
        conn.commit()
