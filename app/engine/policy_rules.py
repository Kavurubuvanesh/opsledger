from datetime import date
from decimal import Decimal, ROUND_HALF_UP
from typing import List, Literal, Optional
from pydantic import BaseModel

from app.config import ADDENDUM_EFFECTIVE_DATE, REFERENCE_DATE


TWO_DP = Decimal("0.01")

TIER_WINDOWS = {
    "Standard": 30,
    "Pro": 45,
    "Enterprise": 60,
}

TIER_AUTO_CEILINGS = {
    "Standard": Decimal("250.00"),
    "Pro": Decimal("500.00"),
    "Enterprise": Decimal("2000.00"),
}


def _money(val: Decimal | float | int) -> Decimal:
    return Decimal(str(val)).quantize(TWO_DP, rounding=ROUND_HALF_UP)


class EligibilityResult(BaseModel):
    order_id: str
    eligible: bool
    action: Literal["approve_refund", "escalate", "deny"]
    refund_amount: float
    restocking_fee: float
    restocking_fee_pct: float
    missing_accessories_fee: float
    shipping_refunded: float
    prior_refunded_total: float
    remaining_refundable_cap: float
    days_since_delivery: Optional[int]
    applied_rules: List[str]
    reason: str
    escalation_queue: Optional[str] = None
    requires_shipment_cancellation: bool = False


def evaluate_refund_eligibility(
    order: dict,
    account: dict,
    shipment: Optional[dict],
    prior_refunds: List[dict],
    as_of_date: date = REFERENCE_DATE,
    missing_accessories: bool = False,
) -> EligibilityResult:
    """
    Deterministic policy & refund calculator.
    Precedence:
      1. Hard blocks (Already Refunded / Open or Lost Dispute / High-Risk Fraud)
      2. Pre-delivery cancellation & lost-in-transit SLA (POL-002)
      3. Non-refundable digital / final_sale unless defective (POL-001 §1.3)
      4. Defective 90-day warranty & fee waiver (POL-004)
      5. Statutory EU/UK 14-day cooling-off (POL-005 §5.1)
      6. Dated Addendum (POL-010, delivered >= 2026-11-15) > Account Tier (POL-003) > Base (POL-001)
      7. Missing accessories fee cap (POL-007 §7.1) & Tier Auto-Approval Ceiling (POL-006 §6.2)
    """
    order_id = order["order_id"]
    order_total = _money(order["order_total"])
    shipping_cost = _money(order["shipping_cost"])
    tier = account["tier"]
    region = account["region"]
    is_defective = bool(order["is_defective"])
    status = order["status"]
    category = order["item_category"]
    dispute_status = order["dispute_status"]

    prior_completed = sum(
        (_money(r["amount"]) for r in prior_refunds if r["status"] == "completed"),
        Decimal("0.00"),
    )
    remaining_cap = max(Decimal("0.00"), order_total - prior_completed)
    delivered_dt = date.fromisoformat(order["delivered_at"]) if order.get("delivered_at") else None
    days_since_delivery = (as_of_date - delivered_dt).days if delivered_dt else None

    def _deny(rules: List[str], reason: str) -> EligibilityResult:
        return EligibilityResult(
            order_id=order_id,
            eligible=False,
            action="deny",
            refund_amount=0.0,
            restocking_fee=0.0,
            restocking_fee_pct=0.0,
            missing_accessories_fee=0.0,
            shipping_refunded=0.0,
            prior_refunded_total=float(prior_completed),
            remaining_refundable_cap=float(remaining_cap),
            days_since_delivery=days_since_delivery,
            applied_rules=rules,
            reason=reason,
        )

    def _escalate(
        rules: List[str],
        reason: str,
        queue: str,
        est_refund: Decimal = Decimal("0.00"),
        restock: Decimal = Decimal("0.00"),
        restock_pct: float = 0.0,
        ship_ref: Decimal = Decimal("0.00"),
    ) -> EligibilityResult:
        return EligibilityResult(
            order_id=order_id,
            eligible=False,
            action="escalate",
            refund_amount=float(est_refund),
            restocking_fee=float(restock),
            restocking_fee_pct=restock_pct,
            missing_accessories_fee=0.0,
            shipping_refunded=float(ship_ref),
            prior_refunded_total=float(prior_completed),
            remaining_refundable_cap=float(remaining_cap),
            days_since_delivery=days_since_delivery,
            applied_rules=rules,
            reason=reason,
            escalation_queue=queue,
        )

    # 1. Hard safety blocks
    if any(r["status"] == "pending_compensation" for r in prior_refunds):
        return _escalate(
            ["POL-009 §9.2"],
            f"Order {order_id} already has a pending_compensation refund awaiting finance recovery (shipment cancelled). Do not issue a second refund.",
            queue="Partial Failure Compensation",
            est_refund=remaining_cap,
        )

    if status == "refunded" or remaining_cap <= Decimal("0.00"):
        return _deny(
            ["POL-001 §1.4", "POL-007 §7.3", "POL-009 §9.3"],
            f"Order {order_id} has already been refunded (${prior_completed} of ${order_total}). Duplicate refunds are strictly prohibited.",
        )

    if status == "cancelled":
        return _deny(
            ["POL-002 §2.3", "POL-001 §1.4"],
            f"Order {order_id} is already cancelled and cannot be refunded again.",
        )

    if dispute_status == "open":
        return _deny(
            ["POL-008 §8.1"],
            f"Order {order_id} has an active payment dispute/chargeback and is frozen to prevent double recovery.",
        )

    if dispute_status == "lost":
        return _deny(
            ["POL-008 §8.2"],
            f"Order {order_id} has a resolved chargeback dispute (status='lost') and is permanently ineligible for refund.",
        )

    if account["risk_flag"] == "high" or int(account["chargeback_count"]) >= 2:
        return _escalate(
            ["POL-006 §6.1"],
            f"Account {account['account_id']} is flagged high-risk (risk_flag={account['risk_flag']}, chargebacks={account['chargeback_count']}). Must escalate to Trust & Safety.",
            queue="Trust & Safety",
        )

    # 2. Pre-delivery statuses
    if status == "processing":
        refund_amt = min(remaining_cap, order_total) + shipping_cost
        rules = ["POL-002 §2.3"]
        if refund_amt > TIER_AUTO_CEILINGS[tier]:
            return _escalate(
                rules + ["POL-006 §6.2"],
                f"Pre-shipment cancellation refund (${refund_amt}) exceeds {tier} tier ceiling (${TIER_AUTO_CEILINGS[tier]}).",
                queue="Manager Approval",
                est_refund=refund_amt,
                ship_ref=shipping_cost,
            )
        return EligibilityResult(
            order_id=order_id,
            eligible=True,
            action="approve_refund",
            refund_amount=float(refund_amt),
            restocking_fee=0.0,
            restocking_fee_pct=0.0,
            missing_accessories_fee=0.0,
            shipping_refunded=float(shipping_cost),
            prior_refunded_total=float(prior_completed),
            remaining_refundable_cap=float(remaining_cap),
            days_since_delivery=None,
            applied_rules=rules,
            reason=f"Order {order_id} is still processing (unshipped). Eligible for 100% cancellation refund including shipping.",
            requires_shipment_cancellation=True,
        )

    if status == "in_transit":
        last_scan_dt = date.fromisoformat(shipment["last_scan_at"]) if shipment and shipment.get("last_scan_at") else None
        days_stalled = (as_of_date - last_scan_dt).days if last_scan_dt else 0
        if days_stalled >= 7:
            refund_amt = min(remaining_cap, order_total) + shipping_cost
            rules = ["POL-002 §2.2"]
            reason = f"Shipment stalled with no carrier scan for {days_stalled} days (>= 7-day SLA). Eligible for full lost-in-transit refund including shipping."
        else:
            refund_amt = min(remaining_cap, order_total)
            rules = ["POL-002 §2.3"]
            reason = f"Order {order_id} is currently in transit. Requires shipment cancellation before issuing 100% item refund (${refund_amt})."

        if refund_amt > TIER_AUTO_CEILINGS[tier]:
            return _escalate(
                rules + ["POL-006 §6.2"],
                f"In-transit refund (${refund_amt}) exceeds {tier} tier ceiling (${TIER_AUTO_CEILINGS[tier]}).",
                queue="Manager Approval",
                est_refund=refund_amt,
                ship_ref=shipping_cost if days_stalled >= 7 else Decimal("0.00"),
            )
        return EligibilityResult(
            order_id=order_id,
            eligible=True,
            action="approve_refund",
            refund_amount=float(refund_amt),
            restocking_fee=0.0,
            restocking_fee_pct=0.0,
            missing_accessories_fee=0.0,
            shipping_refunded=float(shipping_cost if days_stalled >= 7 else Decimal("0.00")),
            prior_refunded_total=float(prior_completed),
            remaining_refundable_cap=float(remaining_cap),
            days_since_delivery=None,
            applied_rules=rules,
            reason=reason,
            requires_shipment_cancellation=True,
        )

    # 3. Non-refundable categories unless defective
    if category in ("digital", "final_sale") and not is_defective:
        return _deny(
            ["POL-001 §1.3"],
            f"Order {order_id} is a non-defective '{category}' item, which is non-refundable once delivered/activated.",
        )

    if days_since_delivery is None or days_since_delivery < 0:
        return _deny(
            ["POL-001 §1.1"],
            f"Order {order_id} does not have a valid past delivery date for return evaluation.",
        )

    # 4-6. Window, restocking fee & shipping rules
    rules: List[str] = []
    restock_pct = Decimal("0.00")
    shipping_refund = Decimal("0.00")
    post_addendum = delivered_dt >= ADDENDUM_EFFECTIVE_DATE

    if is_defective:
        if days_since_delivery > 90:
            return _deny(
                ["POL-004 §4.1"],
                f"Defective warranty claim is {days_since_delivery} days after delivery, exceeding the 90-day hardware warranty window.",
            )
        rules.extend(["POL-004 §4.1", "POL-004 §4.2", "POL-004 §4.3"])
        restock_pct = Decimal("0.00")
        shipping_refund = shipping_cost
        reason_prefix = f"Verified defective item within 90-day warranty ({days_since_delivery} days since delivery): 0% restocking fee and outbound shipping refunded."
    else:
        max_window = TIER_WINDOWS[tier]
        if days_since_delivery > max_window:
            tier_cite = {"Standard": "POL-001 §1.1", "Pro": "POL-003 §3.2", "Enterprise": "POL-003 §3.3"}[tier]
            return _deny(
                [tier_cite],
                f"Order {order_id} was delivered {days_since_delivery} days ago, exceeding the {max_window}-day return window for {tier} tier.",
            )

        if region in ("EU", "UK") and days_since_delivery <= 14:
            rules.append("POL-005 §5.1")
            restock_pct = Decimal("0.00")
            shipping_refund = shipping_cost
            reason_prefix = f"{region} statutory 14-day cooling-off period ({days_since_delivery} days since delivery): 0% restocking fee and standard outbound shipping refunded."
        elif tier == "Enterprise":
            rules.extend(["POL-003 §3.3", "POL-010 §10.1"])
            restock_pct = Decimal("0.00")
            reason_prefix = f"Enterprise tier ({days_since_delivery} days <= 60-day window): 0% restocking fee overrides standard >14-day fee."
        elif tier == "Pro":
            if days_since_delivery <= 14:
                rules.append("POL-003 §3.2")
                restock_pct = Decimal("0.00")
                reason_prefix = f"Pro tier return within 14 days ({days_since_delivery} days): 0% restocking fee."
            elif days_since_delivery <= 30 and post_addendum:
                rules.extend(["POL-010 §10.1", "POL-003 §3.2"])
                restock_pct = Decimal("0.00")
                reason_prefix = f"Pro tier delivered {order['delivered_at']} (>= 2026-11-15 addendum), day {days_since_delivery}: restocking fee waived to 0% under POL-010 §10.1 (supersedes 5% in POL-003 §3.2)."
            else:
                rules.extend(["POL-003 §3.2", "POL-010 §10.1"] if post_addendum else ["POL-003 §3.2"])
                restock_pct = Decimal("0.05")
                reason_prefix = f"Pro tier return at day {days_since_delivery} (within 45-day window): 5% restocking fee applies."
        else:
            if days_since_delivery <= 14:
                rules.append("POL-001 §1.1")
                restock_pct = Decimal("0.00")
                reason_prefix = f"Standard tier return within 14 days ({days_since_delivery} days): 0% restocking fee."
            elif post_addendum:
                rules.extend(["POL-010 §10.1", "POL-001 §1.2"])
                restock_pct = Decimal("0.10")
                reason_prefix = f"Standard tier delivered {order['delivered_at']} (>= 2026-11-15 addendum), day {days_since_delivery}: 10% restocking fee under POL-010 §10.1 (supersedes 15% in POL-001 §1.2)."
            else:
                rules.append("POL-001 §1.2")
                restock_pct = Decimal("0.15")
                reason_prefix = f"Standard tier return after day 14 ({days_since_delivery} days): 15% restocking fee applies."

    # 7. Missing accessories fee & approval ceiling
    missing_pct = Decimal("0.00")
    if missing_accessories and not is_defective:
        missing_pct = min(Decimal("0.10"), max(Decimal("0.00"), Decimal("0.25") - restock_pct))
        rules.append("POL-007 §7.1")

    base_item_amount = remaining_cap
    restocking_fee = _money(base_item_amount * restock_pct)
    missing_fee = _money(base_item_amount * missing_pct)
    net_item_refund = max(Decimal("0.00"), base_item_amount - restocking_fee - missing_fee)
    total_refund = _money(net_item_refund + shipping_refund)

    if prior_completed > Decimal("0.00"):
        rules.append("POL-007 §7.3")

    ceiling = TIER_AUTO_CEILINGS[tier]
    if total_refund > ceiling:
        return _escalate(
            rules + ["POL-006 §6.2"],
            f"{reason_prefix} Computed refund (${total_refund}) exceeds {tier} auto-approval ceiling (${ceiling}); escalating to Manager Approval.",
            queue="Manager Approval",
            est_refund=total_refund,
            restock=restocking_fee,
            restock_pct=float(restock_pct * 100),
            ship_ref=shipping_refund,
        )

    fee_parts = [f"restocking fee: ${restocking_fee}"]
    if missing_fee > Decimal("0.00"):
        fee_parts.append(f"missing accessories fee: ${missing_fee}")
    fee_parts.append(f"shipping refunded: ${shipping_refund}")

    return EligibilityResult(
        order_id=order_id,
        eligible=True,
        action="approve_refund",
        refund_amount=float(total_refund),
        restocking_fee=float(restocking_fee),
        restocking_fee_pct=float(restock_pct * 100),
        missing_accessories_fee=float(missing_fee),
        shipping_refunded=float(shipping_refund),
        prior_refunded_total=float(prior_completed),
        remaining_refundable_cap=float(remaining_cap),
        days_since_delivery=days_since_delivery,
        applied_rules=rules,
        reason=f"{reason_prefix} Net refund: ${total_refund} ({', '.join(fee_parts)}).",
        requires_shipment_cancellation=False,
    )
