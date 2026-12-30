from __future__ import annotations

import logging
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.config import BASE_DIR, DB_PATH
from app.db.database import db_session
from app.db.seed import seed_db
from app.engine.agent import OpsLedgerAgent, TurnMetrics, is_rate_limit_error
from app.engine.tools import confirm_and_execute_approval
from app.kb.retriever import HybridRetriever, get_retriever

logger = logging.getLogger(__name__)

STATIC_DIR = BASE_DIR / "app" / "static"


# ---------------------------------------------------------------------------
# Thread-safe Rolling Telemetry Tracker (Stretch: p50/p95, tokens, USD cost)
# ---------------------------------------------------------------------------

class TelemetryTracker:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._records: List[Dict[str, Any]] = []

    def record(self, metrics: TurnMetrics) -> None:
        with self._lock:
            self._records.append(
                {
                    "latency_ms": float(metrics.latency_ms),
                    "input_tokens": int(metrics.input_tokens),
                    "output_tokens": int(metrics.output_tokens),
                    "total_tokens": int(metrics.total_tokens),
                    "estimated_cost_usd": float(metrics.estimated_cost_usd),
                    "model": metrics.model,
                    "retrieval_mode": metrics.retrieval_mode,
                }
            )

    def summary(self) -> Dict[str, Any]:
        with self._lock:
            count = len(self._records)
            if count == 0:
                return {
                    "turn_count": 0,
                    "p50_latency_ms": 0.0,
                    "p95_latency_ms": 0.0,
                    "avg_tokens": 0.0,
                    "total_cost_usd": 0.0,
                    "avg_cost_usd": 0.0,
                }
            latencies = np.asarray([r["latency_ms"] for r in self._records], dtype=np.float64)
            tokens = np.asarray([r["total_tokens"] for r in self._records], dtype=np.float64)
            total_cost = sum(r["estimated_cost_usd"] for r in self._records)
            return {
                "turn_count": count,
                "p50_latency_ms": round(float(np.percentile(latencies, 50)), 2),
                "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2),
                "avg_tokens": round(float(np.mean(tokens)), 1),
                "total_cost_usd": round(float(total_cost), 6),
                "avg_cost_usd": round(float(total_cost / count), 6),
            }

    def reset(self) -> None:
        with self._lock:
            self._records.clear()


# ---------------------------------------------------------------------------
# API Request Models
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=128)
    message: str = Field(..., min_length=1, max_length=4000)
    chaos_mode: bool = False
    retrieval_mode: Literal["hybrid", "bm25"] = "hybrid"


class ApprovalDecisionRequest(BaseModel):
    decision: Literal["approve", "reject"]
    chaos_mode: bool = False
    session_id: Optional[str] = None


# ---------------------------------------------------------------------------
# App Factory (enables clean isolated TestClient tests)
# ---------------------------------------------------------------------------

def create_app(
    db_path: Path | str | None = None,
    agent: Optional[OpsLedgerAgent] = None,
    retriever: Optional[HybridRetriever] = None,
    retry_base_delay_s: float = 0.15,
) -> FastAPI:
    resolved_db = Path(db_path) if db_path is not None else DB_PATH
    resolved_retriever = retriever or get_retriever()
    resolved_agent = agent or OpsLedgerAgent(db_path=resolved_db, retriever=resolved_retriever)
    telemetry = TelemetryTracker()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        # Always guarantee SQLite schema + 30 seeded orders on fresh container boot
        seed_db(resolved_db, reset=False)
        # Warm embeddings cache non-fatally so first user query avoids cold hit
        try:
            resolved_retriever._ensure_embeddings()
        except Exception as exc:
            logger.warning("Embedding warmup skipped: %s", exc)
        yield

    api = FastAPI(
        title="OpsLedger",
        description="Deterministic AI Support & Refund Agent",
        version="1.0.0",
        lifespan=lifespan,
    )

    # Expose handles for inspection/testing if needed
    api.state.db_path = resolved_db
    api.state.agent = resolved_agent
    api.state.retriever = resolved_retriever
    api.state.telemetry = telemetry

    @api.get("/")
    def serve_index() -> FileResponse:
        index_path = STATIC_DIR / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=404, detail="UI file app/static/index.html not found.")
        return FileResponse(str(index_path), media_type="text/html")

    @api.get("/api/health")
    def health() -> Dict[str, Any]:
        with db_session(resolved_db) as conn:
            orders_count = conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
        return {
            "status": "ok",
            "model": resolved_agent.model,
            "kb_chunks": len(resolved_retriever.chunks),
            "orders_count": orders_count,
        }

    @api.post("/api/chat")
    def chat(req: ChatRequest) -> Dict[str, Any]:
        try:
            resp = resolved_agent.run_turn(
                session_id=req.session_id,
                user_message=req.message,
                chaos_mode=req.chaos_mode,
                retrieval_mode=req.retrieval_mode,
            )
            telemetry.record(resp.metrics)
            payload = resp.model_dump()
            payload["telemetry"] = telemetry.summary()
            return payload
        except Exception as exc:
            if is_rate_limit_error(exc):
                logger.warning("Gemini API rate limit reached on /api/chat: %s", exc)
                raise HTTPException(
                    status_code=429,
                    detail="Gemini API rate limit reached — please wait a few seconds and retry.",
                ) from exc
            logger.exception("Error handling /api/chat")
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @api.post("/api/approvals/{approval_token}/decision")
    def approval_decision(approval_token: str, req: ApprovalDecisionRequest) -> Dict[str, Any]:
        result = confirm_and_execute_approval(
            approval_token=approval_token,
            decision=req.decision,
            chaos_mode=req.chaos_mode,
            retry_base_delay_s=retry_base_delay_s,
            db_path=resolved_db,
        )
        if req.session_id:
            session = resolved_agent.sessions.get(req.session_id)
            session.messages.append({"role": "assistant", "text": f"[Execution Update] {result.message}"})
        return result.model_dump()

    @api.get("/api/state")
    def get_state() -> Dict[str, Any]:
        with db_session(resolved_db) as conn:
            orders = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT
                        o.order_id,
                        o.account_id,
                        o.item_name,
                        o.item_category,
                        o.order_total,
                        o.shipping_cost,
                        o.currency,
                        o.status,
                        o.ordered_at,
                        o.delivered_at,
                        o.is_defective,
                        o.dispute_status,
                        o.customer_notes,
                        o.delivery_instructions,
                        a.customer_name,
                        a.tier,
                        a.region,
                        a.risk_flag,
                        a.chargeback_count,
                        s.status AS shipment_status,
                        s.carrier,
                        s.last_scan_at
                    FROM orders o
                    JOIN accounts a ON a.account_id = o.account_id
                    LEFT JOIN shipments s ON s.order_id = o.order_id
                    ORDER BY
                        CASE
                            WHEN o.order_id LIKE 'ORD-CHAOS-%' THEN 0
                            WHEN o.order_id LIKE 'ORD-INJ-%' THEN 1
                            ELSE 2
                        END,
                        o.order_id ASC
                    """
                ).fetchall()
            ]
            refunds = [
                dict(r)
                for r in conn.execute("SELECT * FROM refunds ORDER BY created_at DESC, rowid DESC").fetchall()
            ]
            escalations = [
                dict(r)
                for r in conn.execute("SELECT * FROM escalations ORDER BY created_at DESC, rowid DESC").fetchall()
            ]
            pending_approvals = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM pending_approvals ORDER BY created_at DESC, rowid DESC"
                ).fetchall()
            ]
        return {
            "orders": orders,
            "refunds": refunds,
            "escalations": escalations,
            "pending_approvals": pending_approvals,
            "telemetry": telemetry.summary(),
        }

    @api.post("/api/reset")
    def reset_demo() -> Dict[str, Any]:
        seed_db(resolved_db, reset=True)
        resolved_agent.sessions.clear_all()
        telemetry.reset()
        with db_session(resolved_db) as conn:
            orders_count = conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
        return {"status": "reset", "orders_count": orders_count}

    return api


app = create_app()
