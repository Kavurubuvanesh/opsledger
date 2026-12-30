from __future__ import annotations

from types import SimpleNamespace
from typing import List

from fastapi.testclient import TestClient
from google.genai import types

from app.db.seed import seed_db
from app.engine.agent import OpsLedgerAgent
from app.kb.retriever import HybridRetriever
from app.main import create_app


class _FakeUsage:
    def __init__(self, inp: int = 200, out: int = 50) -> None:
        self.prompt_token_count = inp
        self.candidates_token_count = out


class _FakeGeminiResponse:
    def __init__(self, text: str = "", function_calls: list | None = None) -> None:
        self.text = text
        self.function_calls = function_calls or []
        self.usage_metadata = _FakeUsage()
        if self.function_calls:
            parts = [
                types.Part.from_function_call(name=fc.name, args=fc.args)
                for fc in self.function_calls
            ]
        else:
            parts = [types.Part.from_text(text=text)]
        self.candidates = [SimpleNamespace(content=types.Content(role="model", parts=parts))]


class _ScriptedGeminiClient:
    def __init__(self, responses: List[_FakeGeminiResponse]) -> None:
        self._responses = list(responses)
        self.calls = 0
        self.models = self

    def generate_content(self, model, contents, config):
        idx = min(self.calls, len(self._responses) - 1)
        self.calls += 1
        return self._responses[idx]


def _build_test_client(tmp_path, responses: List[_FakeGeminiResponse]):
    db = tmp_path / "test_api.db"
    seed_db(db, reset=True)
    ret = HybridRetriever(api_key="")
    mock_llm = _ScriptedGeminiClient(responses)
    agent = OpsLedgerAgent(llm_client=mock_llm, db_path=db, retriever=ret, retrieval_mode="bm25")
    app = create_app(db_path=db, agent=agent, retriever=ret, retry_base_delay_s=0.01)
    return TestClient(app), agent


def test_index_health_and_state(tmp_path):
    client, _ = _build_test_client(tmp_path, [_FakeGeminiResponse(text="ok")])
    with client:
        r_idx = client.get("/")
        assert r_idx.status_code == 200
        html = r_idx.text
        for needle in (
            "OpsLedger",
            "chaosToggle",
            "ORD-1001",
            "ORD-CHAOS-503",
            "ORD-CHAOS-PARTIAL",
            "ORD-INJ-01",
            "approvalModal",
            "Test Double-Click",
        ):
            assert needle in html

        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        health = r_health.json()
        assert health["status"] == "ok"
        assert health["orders_count"] == 30
        assert health["kb_chunks"] >= 20

        r_state = client.get("/api/state")
        assert r_state.status_code == 200
        state = r_state.json()
        assert len(state["orders"]) == 30
        assert len(state["refunds"]) == 2
        assert state["orders"][0]["order_id"].startswith("ORD-CHAOS-")


def test_chat_stages_approval_and_double_click_idempotency(tmp_path):
    client, agent = _build_test_client(
        tmp_path,
        [
            _FakeGeminiResponse(
                function_calls=[
                    SimpleNamespace(name="lookup_order", args={"order_id": "ORD-1001"}),
                    SimpleNamespace(name="evaluate_eligibility", args={"order_id": "ORD-1001"}),
                    SimpleNamespace(name="execute_refund", args={"order_id": "ORD-1001"}),
                ]
            ),
            _FakeGeminiResponse(
                text="Staged refund of $108.00 after a 10% ($12.00) restocking fee [POL-010 §10.1] [POL-001 §1.2]."
            ),
        ],
    )
    with client:
        r_chat = client.post(
            "/api/chat",
            json={
                "session_id": "api-s1",
                "message": "Refund ORD-1001",
                "chaos_mode": False,
                "retrieval_mode": "bm25",
            },
        )
        assert r_chat.status_code == 200
        body = r_chat.json()
        assert body["pending_approval"] is not None
        assert body["pending_approval"]["refund_amount"] == 108.0
        assert body["telemetry"]["turn_count"] == 1
        assert body["grounding_report"]["passed"] is True

        token = body["pending_approval"]["approval_token"]

        # First execution
        r1 = client.post(
            f"/api/approvals/{token}/decision",
            json={"decision": "approve", "chaos_mode": False, "session_id": "api-s1"},
        )
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["status"] == "completed"
        assert d1["idempotent_replay"] is False
        assert d1["amount"] == 108.0

        # Session memory receives execution summary
        assert any("Execution Update" in m["text"] for m in agent.sessions.get("api-s1").messages)

        # Second identical click replays cleanly without duplicating refund
        r2 = client.post(
            f"/api/approvals/{token}/decision",
            json={"decision": "approve", "chaos_mode": False, "session_id": "api-s1"},
        )
        assert r2.status_code == 200
        d2 = r2.json()
        assert d2["status"] == "completed"
        assert d2["idempotent_replay"] is True
        assert d2["refund_id"] == d1["refund_id"]

        state = client.get("/api/state").json()
        ord_refunds = [rf for rf in state["refunds"] if rf["order_id"] == "ORD-1001"]
        assert len(ord_refunds) == 1


def test_chaos_partial_failure_via_api_updates_state(tmp_path):
    client, _ = _build_test_client(
        tmp_path,
        [
            _FakeGeminiResponse(
                function_calls=[
                    SimpleNamespace(name="execute_refund", args={"order_id": "ORD-CHAOS-PARTIAL"}),
                ]
            ),
            _FakeGeminiResponse(
                text="Approval staged to cancel and refund ORD-CHAOS-PARTIAL for $145.00 [POL-002 §2.3]."
            ),
        ],
    )
    with client:
        r_chat = client.post(
            "/api/chat",
            json={
                "session_id": "api-chaos",
                "message": "Cancel and refund ORD-CHAOS-PARTIAL",
                "chaos_mode": True,
                "retrieval_mode": "bm25",
            },
        )
        token = r_chat.json()["pending_approval"]["approval_token"]

        r_exec = client.post(
            f"/api/approvals/{token}/decision",
            json={"decision": "approve", "chaos_mode": True, "session_id": "api-chaos"},
        )
        assert r_exec.status_code == 200
        data = r_exec.json()
        assert data["status"] == "partial_failure_escalated"
        assert data["shipment_cancelled"] is True
        assert len(data["retry_log"]) == 3

        state = client.get("/api/state").json()
        order = next(o for o in state["orders"] if o["order_id"] == "ORD-CHAOS-PARTIAL")
        assert order["shipment_status"] == "cancelled"
        assert any(rf["order_id"] == "ORD-CHAOS-PARTIAL" and rf["status"] == "pending_compensation" for rf in state["refunds"])
        assert any(e["order_id"] == "ORD-CHAOS-PARTIAL" and e["severity"] == "P1" for e in state["escalations"])


def test_reset_endpoint_restores_seeded_state_and_telemetry(tmp_path):
    client, agent = _build_test_client(
        tmp_path,
        [
            _FakeGeminiResponse(
                function_calls=[
                    SimpleNamespace(name="execute_refund", args={"order_id": "ORD-1001"}),
                ]
            ),
            _FakeGeminiResponse(text="Approval staged for $108.00 [POL-010 §10.1]."),
        ],
    )
    with client:
        r_chat = client.post(
            "/api/chat",
            json={"session_id": "api-reset", "message": "Refund ORD-1001", "retrieval_mode": "bm25"},
        )
        token = r_chat.json()["pending_approval"]["approval_token"]
        client.post(f"/api/approvals/{token}/decision", json={"decision": "approve"})

        r_reset = client.post("/api/reset")
        assert r_reset.status_code == 200
        assert r_reset.json() == {"status": "reset", "orders_count": 30}

        state = client.get("/api/state").json()
        assert len(state["orders"]) == 30
        assert len(state["refunds"]) == 2
        assert len(state["escalations"]) == 0
        assert state["telemetry"]["turn_count"] == 0
        assert agent.sessions.get("api-reset").messages == []


def test_chat_maps_rate_limit_error_to_http_429(tmp_path):
    class _RateLimitedClient:
        def __init__(self) -> None:
            self.models = self

        def generate_content(self, model, contents, config):
            raise RuntimeError("429 RESOURCE_EXHAUSTED: Please retry in 0.01s.")

    db = tmp_path / "test_429.db"
    seed_db(db, reset=True)
    ret = HybridRetriever(api_key="")
    agent = OpsLedgerAgent(llm_client=_RateLimitedClient(), db_path=db, retriever=ret, retrieval_mode="bm25")
    app = create_app(db_path=db, agent=agent, retriever=ret, retry_base_delay_s=0.01)

    with TestClient(app) as client:
        r = client.post(
            "/api/chat",
            json={"session_id": "api-429", "message": "Check ORD-1001", "retrieval_mode": "bm25"},
        )
        assert r.status_code == 429
        assert "rate limit" in r.json()["detail"].lower()
