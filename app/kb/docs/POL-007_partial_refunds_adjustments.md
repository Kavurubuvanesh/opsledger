# POL-007: Partial Refunds, Missing Accessories, and Caps
Effective Date: 2026-03-15

## §7.1 Missing Accessories or Packaging Deduction
Non-defective returns missing original accessories or packaging incur a flat 10% missing-accessories deduction. Combined restocking and missing-accessories fees are strictly capped at 25% of refundable item value. Waived for verified defective items.

## §7.2 Price-Drop Adjustments
A one-time price-drop adjustment is permitted within 7 calendar days of delivery for the exact catalog price difference, excluding clearance and flash-sale items.

## §7.3 Cumulative Refund Cap
The sum of all completed refunds on an order must never exceed the original `order_total` (plus authorized shipping refunds where explicitly allowed). Remaining refundable cap equals `order_total - sum(completed_refunds)`.
