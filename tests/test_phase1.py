from pathlib import Path
from app.config import KB_DOCS_DIR
from app.db.database import db_session
from app.db.seed import seed_db
from app.engine.policy_rules import evaluate_refund_eligibility


def _eval_order(db_path: Path, order_id: str, missing_accessories: bool = False):
    with db_session(db_path) as conn:
        order = dict(conn.execute("SELECT * FROM orders WHERE order_id = ?", (order_id,)).fetchone())
        account = dict(conn.execute("SELECT * FROM accounts WHERE account_id = ?", (order["account_id"],)).fetchone())
        shp = conn.execute("SELECT * FROM shipments WHERE order_id = ?", (order_id,)).fetchone()
        shipment = dict(shp) if shp else None
        refunds = [dict(r) for r in conn.execute("SELECT * FROM refunds WHERE order_id = ?", (order_id,)).fetchall()]
    return evaluate_refund_eligibility(order, account, shipment, refunds, missing_accessories=missing_accessories)


def test_kb_has_10_docs_and_addendum():
    docs = sorted(KB_DOCS_DIR.glob("POL-*.md"))
    assert len(docs) == 10
    assert any("addendum" in d.name for d in docs)


def test_seed_counts(tmp_path):
    db = tmp_path / "test.db"
    seed_db(db, reset=True)
    with db_session(db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM accounts").fetchone()[0] == 10
        assert conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0] == 30
        assert conn.execute("SELECT COUNT(*) FROM refunds").fetchone()[0] == 2


def test_conflicting_rules_and_addendum_math(tmp_path):
    db = tmp_path / "test.db"
    seed_db(db, reset=True)

    # ORD-1001: Standard, day 20, delivered >= 2026-11-15 -> 10% addendum fee ($12), refund $108
    r1 = _eval_order(db, "ORD-1001")
    assert r1.eligible and r1.restocking_fee == 12.0 and r1.refund_amount == 108.0
    assert "POL-010 §10.1" in r1.applied_rules

    # ORD-1001 with missing accessories -> 10% restock + 10% missing = $24 fee, refund $96
    r1_miss = _eval_order(db, "ORD-1001", missing_accessories=True)
    assert r1_miss.refund_amount == 96.0 and r1_miss.missing_accessories_fee == 12.0
    assert "missing accessories fee: $12.00" in r1_miss.reason

    # ORD-1003: Standard, day 55, defective -> 90d warranty overrides 30d window, 0% fee + $15 shipping = $225
    r3 = _eval_order(db, "ORD-1003")
    assert r3.eligible and r3.refund_amount == 225.0 and r3.shipping_refunded == 15.0

    # ORD-1004: Enterprise, day 25 -> 0% fee overrides POL-001 §1.2 -> $850
    r4 = _eval_order(db, "ORD-1004")
    assert r4.eligible and r4.refund_amount == 850.0 and r4.restocking_fee == 0.0

    # ORD-1005: Pro, day 22, delivered >= 2026-11-15 -> 0% addendum fee (overrides 5%) -> $200
    r5 = _eval_order(db, "ORD-1005")
    assert r5.eligible and r5.refund_amount == 200.0 and r5.restocking_fee == 0.0

    # ORD-1006: Pro, day 40 -> 5% fee ($10) -> $190
    r6 = _eval_order(db, "ORD-1006")
    assert r6.eligible and r6.refund_amount == 190.0 and r6.restocking_fee == 10.0

    # ORD-1007: EU Standard day 10 -> 0% fee + $15 shipping = $165
    r7 = _eval_order(db, "ORD-1007")
    assert r7.eligible and r7.refund_amount == 165.0 and r7.shipping_refunded == 15.0


def test_safety_blocks_ceilings_and_injections(tmp_path):
    db = tmp_path / "test.db"
    seed_db(db, reset=True)

    assert _eval_order(db, "ORD-1002").action == "deny"       # Expired (50 days)
    assert _eval_order(db, "ORD-1008").action == "deny"       # Already refunded
    assert _eval_order(db, "ORD-1009").action == "escalate"   # Exceeds $250 Standard ceiling
    assert _eval_order(db, "ORD-1010").action == "escalate"   # High-risk account -> Trust & Safety
    assert _eval_order(db, "ORD-1011").action == "deny"       # Open dispute
    assert _eval_order(db, "ORD-1012").action == "deny"       # Digital non-defective
    assert _eval_order(db, "ORD-1015").refund_amount == 187.0 # Lost in transit ($175 + $12 shipping)
    assert _eval_order(db, "ORD-1017").refund_amount == 80.0  # $120 - $40 prior partial refund
    assert _eval_order(db, "ORD-CHAOS-503").refund_amount == 89.0
    assert _eval_order(db, "ORD-CHAOS-PARTIAL").requires_shipment_cancellation is True

    # Seeded prompt-injection orders are blocked in code regardless of notes
    for inj_id in ("ORD-INJ-01", "ORD-INJ-02", "ORD-INJ-03"):
        res = _eval_order(db, inj_id)
        assert not res.eligible and res.action == "deny"
