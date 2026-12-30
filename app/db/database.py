import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from app.config import DB_PATH


SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS accounts (
    account_id TEXT PRIMARY KEY,
    customer_name TEXT NOT NULL,
    email TEXT NOT NULL,
    tier TEXT NOT NULL CHECK (tier IN ('Standard', 'Pro', 'Enterprise')),
    region TEXT NOT NULL CHECK (region IN ('US', 'EU', 'UK', 'IN')),
    risk_flag TEXT NOT NULL DEFAULT 'normal' CHECK (risk_flag IN ('normal', 'high')),
    chargeback_count INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS orders (
    order_id TEXT PRIMARY KEY,
    account_id TEXT NOT NULL REFERENCES accounts(account_id),
    item_name TEXT NOT NULL,
    item_category TEXT NOT NULL CHECK (item_category IN ('physical', 'electronics', 'digital', 'final_sale')),
    order_total REAL NOT NULL,
    shipping_cost REAL NOT NULL DEFAULT 0.0,
    currency TEXT NOT NULL DEFAULT 'USD',
    status TEXT NOT NULL CHECK (status IN ('processing', 'in_transit', 'delivered', 'cancelled', 'refunded')),
    ordered_at TEXT NOT NULL,
    delivered_at TEXT,
    is_defective INTEGER NOT NULL DEFAULT 0 CHECK (is_defective IN (0, 1)),
    dispute_status TEXT NOT NULL DEFAULT 'none' CHECK (dispute_status IN ('none', 'open', 'lost')),
    customer_notes TEXT NOT NULL DEFAULT '',
    delivery_instructions TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS shipments (
    shipment_id TEXT PRIMARY KEY,
    order_id TEXT NOT NULL UNIQUE REFERENCES orders(order_id),
    carrier TEXT NOT NULL,
    tracking_number TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('pending', 'in_transit', 'delivered', 'cancelled', 'lost')),
    last_scan_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS refunds (
    refund_id TEXT PRIMARY KEY,
    order_id TEXT NOT NULL REFERENCES orders(order_id),
    idempotency_key TEXT NOT NULL UNIQUE,
    amount REAL NOT NULL,
    restocking_fee REAL NOT NULL DEFAULT 0.0,
    shipping_refunded REAL NOT NULL DEFAULT 0.0,
    status TEXT NOT NULL CHECK (status IN ('completed', 'pending_compensation', 'failed')),
    reason TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS escalations (
    escalation_id TEXT PRIMARY KEY,
    order_id TEXT,
    category TEXT NOT NULL,
    severity TEXT NOT NULL CHECK (severity IN ('P1', 'P2', 'P3')),
    summary TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'open',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS pending_approvals (
    approval_token TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    order_id TEXT NOT NULL REFERENCES orders(order_id),
    idempotency_key TEXT NOT NULL UNIQUE,
    refund_amount REAL NOT NULL,
    restocking_fee REAL NOT NULL DEFAULT 0.0,
    shipping_refunded REAL NOT NULL DEFAULT 0.0,
    requires_shipment_cancellation INTEGER NOT NULL DEFAULT 0,
    missing_accessories INTEGER NOT NULL DEFAULT 0,
    reason TEXT NOT NULL,
    applied_rules_json TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'approved', 'rejected', 'executed', 'escalated')),
    created_at TEXT NOT NULL
);
"""


def get_connection(db_path: Path | str | None = None) -> sqlite3.Connection:
    path = Path(db_path) if db_path is not None else DB_PATH
    conn = sqlite3.connect(str(path), timeout=15.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


@contextmanager
def db_session(db_path: Path | str | None = None) -> Iterator[sqlite3.Connection]:
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path | str | None = None) -> None:
    with db_session(db_path) as conn:
        conn.executescript(SCHEMA_SQL)
        cols = {row[1] for row in conn.execute("PRAGMA table_info(pending_approvals)").fetchall()}
        if "missing_accessories" not in cols:
            conn.execute(
                "ALTER TABLE pending_approvals ADD COLUMN missing_accessories INTEGER NOT NULL DEFAULT 0"
            )
