# POL-009: Backend Outage, Retry, and Compensation SOP
Effective Date: 2026-05-01

## §9.1 Transient Gateway Failures (HTTP 503)
When the refund gateway returns a transient HTTP 503 error, the backend retries up to 3 attempts using bounded exponential backoff and the exact same `idempotency_key` to guarantee at-most-once execution.

## §9.2 Partial Failure Compensation and Escalation
If a multi-step cancellation succeeds in cancelling the shipment (`shipments.status = cancelled`) but the refund gateway times out after exhausting retries, the system must immediately log a `pending_compensation` record and open a P1 Compensation Escalation ticket. Never leave a silent half-finished state.

## §9.3 Human Approval and Idempotency Mandate
Every mutating action requires explicit operator approval via a signed approval token and a unique `idempotency_key` enforced at the database layer. Duplicate clicks or retries return the original refund receipt without refunding twice.
