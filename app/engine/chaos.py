from __future__ import annotations

import time
from typing import Callable, List, Tuple

from app.config import MAX_CHAOS_RETRIES

CHAOS_503_ORDER_ID = "ORD-CHAOS-503"
CHAOS_PARTIAL_ORDER_ID = "ORD-CHAOS-PARTIAL"


class GatewayTransientError(Exception):
    """Simulated HTTP 503 transient failure that succeeds on bounded retry."""

    error_code = 503


class GatewayTimeoutError(Exception):
    """Simulated HTTP 504 timeout after an upstream step (e.g. shipment cancel)."""

    error_code = 504


class RetryExhaustedError(Exception):
    """Raised once bounded exponential backoff retries are exhausted."""

    def __init__(self, last_error: Exception, retry_log: List[dict]) -> None:
        super().__init__(str(last_error))
        self.last_error = last_error
        self.retry_log = retry_log


class ChaosPaymentGateway:
    """Deterministic payment gateway simulator with Chaos Mode fault injection."""

    @staticmethod
    def charge_refund(
        order_id: str,
        amount: float,
        idempotency_key: str,
        attempt: int,
        chaos_mode: bool,
    ) -> dict:
        if chaos_mode and order_id == CHAOS_503_ORDER_ID and attempt <= 2:
            raise GatewayTransientError(
                f"HTTP 503 Service Unavailable: Payment gateway temporarily overloaded (attempt {attempt})"
            )

        if chaos_mode and order_id == CHAOS_PARTIAL_ORDER_ID:
            raise GatewayTimeoutError(
                f"HTTP 504 Gateway Timeout: Payment gateway timed out after shipment cancellation (attempt {attempt})"
            )

        return {
            "gateway_tx_id": f"GW-{idempotency_key[-8:].upper()}",
            "status": "settled",
            "order_id": order_id,
            "amount": amount,
            "idempotency_key": idempotency_key,
        }


def execute_with_bounded_retry(
    operation: Callable[[int], dict],
    max_retries: int = MAX_CHAOS_RETRIES,
    base_delay_s: float = 0.15,
) -> Tuple[dict, List[dict]]:
    """
    Runs a gateway operation up to `max_retries` times with bounded exponential
    backoff. Records every attempt so the execution trace shows real retries.
    """
    retry_log: List[dict] = []
    last_exc: Exception | None = None

    for attempt in range(1, max_retries + 1):
        started = time.perf_counter()
        try:
            result = operation(attempt)
            duration_ms = round((time.perf_counter() - started) * 1000, 2)
            retry_log.append(
                {
                    "attempt": attempt,
                    "status": "success",
                    "error_code": None,
                    "error": None,
                    "backoff_ms": 0,
                    "duration_ms": duration_ms,
                }
            )
            return result, retry_log
        except (GatewayTransientError, GatewayTimeoutError) as exc:
            duration_ms = round((time.perf_counter() - started) * 1000, 2)
            last_exc = exc
            backoff_s = min(1.0, base_delay_s * (2 ** (attempt - 1))) if attempt < max_retries else 0.0
            retry_log.append(
                {
                    "attempt": attempt,
                    "status": "error",
                    "error_code": getattr(exc, "error_code", 500),
                    "error": str(exc),
                    "backoff_ms": round(backoff_s * 1000, 1),
                    "duration_ms": duration_ms,
                }
            )
            if backoff_s > 0:
                time.sleep(backoff_s)

    assert last_exc is not None
    raise RetryExhaustedError(last_exc, retry_log)
