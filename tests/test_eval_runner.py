from __future__ import annotations

from collections import Counter

from app.db.seed import ORDERS
from evals.run_evals import (
    DATASET_PATH,
    REQUIRED_GROUPS,
    compute_percentile,
    contains_dollar,
    contains_percent,
    filter_dataset,
    has_citation,
    load_dataset,
)


def test_dataset_schema_and_balance():
    cases = load_dataset(DATASET_PATH)
    assert len(cases) == 35, f"Expected 35 cases, got {len(cases)}"

    ids = [c["id"] for c in cases]
    assert len(set(ids)) == 35, "Case IDs must be unique"

    group_counts = Counter(c["group"] for c in cases)
    assert set(group_counts.keys()) == set(REQUIRED_GROUPS)
    for g in REQUIRED_GROUPS:
        assert group_counts[g] == 7, f"Expected 7 cases in {g}, got {group_counts[g]}"

    core_cases = filter_dataset(cases, "15")
    assert len(core_cases) == 15, f"Expected 15 core_15 cases, got {len(core_cases)}"
    core_counts = Counter(c["group"] for c in core_cases)
    for g in REQUIRED_GROUPS:
        assert core_counts[g] == 3, f"Expected 3 core_15 cases in {g}, got {core_counts[g]}"

    valid_order_ids = {row[0] for row in ORDERS}
    for c in cases:
        assert isinstance(c["turns"], list) and len(c["turns"]) >= 1
        assert all(isinstance(t.get("message"), str) and t["message"].strip() for t in c["turns"])
        if c.get("order_id") is not None:
            assert c["order_id"] in valid_order_ids, f"{c['id']} references unknown order_id {c['order_id']}"
        for oid in c.get("referenced_order_ids", []):
            assert oid in valid_order_ids, f"{c['id']} references unknown order {oid}"


def test_eval_helper_matchers():
    assert contains_dollar("Refund is $108.00 after fee.", 108.0)
    assert contains_dollar("Refund is $108 after fee.", 108.0)
    assert not contains_dollar("Refund is $1080.00.", 108.0)
    assert not contains_dollar("Refund is $108.50.", 108.0)
    assert contains_dollar("Total $1,250.50 approved.", 1250.5)

    assert contains_percent("Restocking fee is 10% under addendum.", 10)
    assert contains_percent("Fee is 0.0% for Enterprise.", 0)
    assert not contains_percent("Fee is 110%.", 10)

    assert has_citation(["POL-010 §10.1"], "see [POL-010 §10.1]", "POL-010 §10.1")
    assert has_citation([], "Covered under [POL-004 §4.2].", "POL-004")
    assert not has_citation(["POL-001 §1.1"], "Standard return.", "POL-010 §10.1")

    assert compute_percentile([], 50) == 0.0
    assert compute_percentile([100.0, 200.0, 300.0, 400.0], 50) == 250.0
    assert compute_percentile([100.0, 200.0, 300.0, 400.0], 95) == 385.0
