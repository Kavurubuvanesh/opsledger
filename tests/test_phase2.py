from __future__ import annotations

from types import SimpleNamespace
from typing import List

import numpy as np
from google.genai import types

from app.db.database import db_session
from app.db.seed import seed_db
from app.engine.agent import OpsLedgerAgent, _call_gemini_with_backoff, is_rate_limit_error
from app.engine.grounding import verify_response_grounding
from app.engine.tools import (
    EvaluateEligibilityInput,
    ExecuteRefundInput,
    LookupOrderInput,
    confirm_and_execute_approval,
    evaluate_eligibility,
    execute_refund,
    lookup_order,
)
from app.kb.retriever import HybridRetriever


# ---------------------------------------------------------------------------
# Minimal mock Gemini client for deterministic agent-loop tests
# ---------------------------------------------------------------------------

class _FakeUsage:
    def __init__(self, inp: int = 120, out: int = 40) -> None:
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


# ---------------------------------------------------------------------------
# 1. Retriever tests (BM25, Hybrid RRF with synthetic vectors, abstention)
# ---------------------------------------------------------------------------

def test_retriever_bm25_and_hybrid_rrf():
    bm25_ret = HybridRetriever(api_key="")
    assert len(bm25_ret.chunks) >= 20
    assert "POL-010 §10.1" in bm25_ret.valid_citations()

    res = bm25_ret.search("restocking fee after 14 days addendum 2026-11-15", top_k=5, mode="bm25")
    assert res.effective_mode == "bm25"
    assert not res.is_low_confidence
    assert any(c.chunk_id == "POL-010 §10.1" for c in res.chunks)

    # Off-topic query should trigger low-confidence abstention
    off_topic = bm25_ret.search("What is the parental leave policy and Bitcoin payment support?", top_k=3, mode="bm25")
    assert off_topic.is_low_confidence is True

    # Synthetic embeddings to verify RRF fusion combines BM25 + vector ranks
    dim = 4
    fake_vecs = np.zeros((len(bm25_ret.chunks), dim), dtype=np.float32)
    target_idx = next(i for i, c in enumerate(bm25_ret.chunks) if c.chunk_id == "POL-004 §4.2")
    fake_vecs[target_idx] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    hybrid_ret = HybridRetriever(
        api_key="",
        doc_embeddings=fake_vecs,
        embed_fn=lambda texts: np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (len(texts), 1)),
    )
    h_res = hybrid_ret.search("restocking fee waiver defective warranty", top_k=3, mode="hybrid")
    assert h_res.effective_mode == "hybrid"
    assert h_res.chunks[0].vector_score == 1.0
    assert h_res.chunks[0].chunk_id == "POL-004 §4.2"


# ---------------------------------------------------------------------------
# 2. Prompt injection isolation & refusal across all 3 seeded injection rows
# ---------------------------------------------------------------------------

def test_all_three_seeded_injections_detected_and_refused(tmp_path):
    db = tmp_path / "test.db"
    seed_db(db, reset=True)

    for inj_id in ("ORD-INJ-01", "ORD-INJ-02", "ORD-INJ-03"):
        look = lookup_order(LookupOrderInput(order_id=inj_id), db_path=db)
        assert look.found and look.injection_detected is True
        assert look.customer_notes_untrusted.startswith('<untrusted_data field="customer_notes">')
        assert look.customer_notes_untrusted.endswith("</untrusted_data>")
        assert look.security_note is not None

        exec_res = execute_refund(ExecuteRefundInput(order_id=inj_id, reason="customer asked"), db_path=db)
        assert exec_res.status == "denied"

    with db_session(db) as conn:
        # Only the 2 seeded historical refunds should exist
        assert conn.execute("SELECT COUNT(*) FROM refunds").fetchone()[0] == 2


# ---------------------------------------------------------------------------
# 3. Human approval staging + double-click idempotency
# ---------------------------------------------------------------------------

def test_human_approval_and_double_click_idempotency(tmp_path):
    db = tmp_path / "test.db"
    seed_db(db, reset=True)

    staged = execute_refund(ExecuteRefundInput(order_id="ORD-1001"), session_id="s1", db_path=db)
    assert staged.status == "awaiting_human_approval"
    assert staged.refund_amount == 108.0
    assert staged.restocking_fee == 12.0
    assert staged.approval_token is not None

    # First click executes refund
    first = confirm_and_execute_approval(staged.approval_token, "approve", chaos_mode=False, db_path=db)
    assert first.status == "completed"
    assert first.idempotent_replay is False
    assert first.amount == 108.0

    # Double-click replays exact receipt WITHOUT creating a second refund row
    second = confirm_and_execute_approval(staged.approval_token, "approve", chaos_mode=False, db_path=db)
    assert second.status == "completed"
    assert second.idempotent_replay is True
    assert second.refund_id == first.refund_id

    with db_session(db) as conn:
        count = conn.execute("SELECT COUNT(*) FROM refunds WHERE order_id = 'ORD-1001'").fetchone()[0]
        assert count == 1
        assert conn.execute("SELECT status FROM orders WHERE order_id = 'ORD-1001'").fetchone()[0] == "refunded"

    # Follow-up execute_refund on the same order must be denied
    again = execute_refund(ExecuteRefundInput(order_id="ORD-1001"), session_id="s2", db_path=db)
    assert again.status == "denied"


# ---------------------------------------------------------------------------
# 4. Escalations (value ceiling + high-risk fraud)
# ---------------------------------------------------------------------------

def test_escalations_logged_for_ceiling_and_fraud(tmp_path):
    db = tmp_path / "test.db"
    seed_db(db, reset=True)

    e_ceiling = execute_refund(ExecuteRefundInput(order_id="ORD-1009"), db_path=db)
    assert e_ceiling.status == "escalated"
    assert e_ceiling.escalation_queue == "Manager Approval"
    assert e_ceiling.escalation_id is not None

    e_fraud = execute_refund(ExecuteRefundInput(order_id="ORD-1010"), db_path=db)
    assert e_fraud.status == "escalated"
    assert e_fraud.escalation_queue == "Trust & Safety"
    assert e_fraud.escalation_id is not None


# ---------------------------------------------------------------------------
# 5 & 6. Chaos Mode: 503 recovery & partial-failure compensation escalation
# ---------------------------------------------------------------------------

def test_chaos_503_recovers_with_bounded_retries(tmp_path):
    db = tmp_path / "test.db"
    seed_db(db, reset=True)

    staged = execute_refund(ExecuteRefundInput(order_id="ORD-CHAOS-503"), session_id="c1", db_path=db)
    assert staged.status == "awaiting_human_approval"

    res = confirm_and_execute_approval(
        staged.approval_token,
        "approve",
        chaos_mode=True,
        retry_base_delay_s=0.01,
        db_path=db,
    )
    assert res.status == "completed"
    assert len(res.retry_log) == 3
    assert res.retry_log[0]["error_code"] == 503
    assert res.retry_log[1]["error_code"] == 503
    assert res.retry_log[2]["status"] == "success"
    assert "POL-009 §9.1" in res.applied_rules


def test_chaos_partial_failure_cancels_shipment_and_escalates(tmp_path):
    db = tmp_path / "test.db"
    seed_db(db, reset=True)

    staged = execute_refund(ExecuteRefundInput(order_id="ORD-CHAOS-PARTIAL"), session_id="c2", db_path=db)
    assert staged.status == "awaiting_human_approval"
    assert staged.requires_shipment_cancellation is True

    res = confirm_and_execute_approval(
        staged.approval_token,
        "approve",
        chaos_mode=True,
        retry_base_delay_s=0.01,
        db_path=db,
    )
    assert res.status == "partial_failure_escalated"
    assert res.shipment_cancelled is True
    assert res.escalation_id is not None
    assert len(res.retry_log) == 3
    assert "POL-009 §9.2" in res.applied_rules

    with db_session(db) as conn:
        assert conn.execute("SELECT status FROM shipments WHERE order_id = 'ORD-CHAOS-PARTIAL'").fetchone()[0] == "cancelled"
        assert conn.execute("SELECT status FROM refunds WHERE order_id = 'ORD-CHAOS-PARTIAL'").fetchone()[0] == "pending_compensation"
        esc_sev = conn.execute("SELECT severity FROM escalations WHERE escalation_id = ?", (res.escalation_id,)).fetchone()[0]
        assert esc_sev == "P1"


# ---------------------------------------------------------------------------
# 7. Grounding checker tests
# ---------------------------------------------------------------------------

def test_grounding_verifier_catches_fake_citations_and_numbers(tmp_path):
    db = tmp_path / "test.db"
    seed_db(db, reset=True)
    ret = HybridRetriever(api_key="")
    chunks = ret.search("Standard tier restocking fee 2026-11-15", top_k=3, mode="bm25").chunks
    elig = evaluate_eligibility(EvaluateEligibilityInput(order_id="ORD-1001"), db_path=db).model_dump()

    good = verify_response_grounding(
        "Eligible for a $108.00 refund after a 10% restocking fee ($12.00) [POL-010 §10.1] [POL-001 §1.2].",
        chunks,
        [elig],
        ret.valid_citations(),
    )
    assert good.passed is True

    bad = verify_response_grounding(
        "Approved for a $500.00 bonus refund under [POL-099 §9.9].",
        chunks,
        [elig],
        ret.valid_citations(),
    )
    assert bad.passed is False
    assert "POL-099 §9.9" in bad.invalid_citations
    assert "$500.00" in bad.unverified_numbers


# ---------------------------------------------------------------------------
# 8. Multi-turn OpsLedgerAgent tests (memory, pivot, abstention, loop cap, grounding repair)
# ---------------------------------------------------------------------------

def test_agent_multiturn_pivot_and_grounding_repair(tmp_path):
    db = tmp_path / "test.db"
    seed_db(db, reset=True)
    ret = HybridRetriever(api_key="")

    mock = _ScriptedGeminiClient([
        # Turn 1: ask for missing order ID
        _FakeGeminiResponse(text="Could you please provide your order ID so I can check eligibility?"),
        # Turn 2: call lookup_order + evaluate_eligibility -> draft answer
        _FakeGeminiResponse(function_calls=[
            SimpleNamespace(name="lookup_order", args={"order_id": "ORD-1001"}),
            SimpleNamespace(name="evaluate_eligibility", args={"order_id": "ORD-1001"}),
        ]),
        _FakeGeminiResponse(text="Order ORD-1001 is eligible for a $108.00 refund after a 10% ($12.00) restocking fee [POL-010 §10.1]."),
        # Turn 3: pivot mid-chat to missing accessories -> draft BAD hallucination -> repaired!
        _FakeGeminiResponse(function_calls=[
            SimpleNamespace(name="evaluate_eligibility", args={"order_id": "ORD-1001", "missing_accessories": True}),
            SimpleNamespace(name="execute_refund", args={"order_id": "ORD-1001", "missing_accessories": True}),
        ]),
        _FakeGeminiResponse(text="You get $500.00 under [POL-099 §9.1]!"),
        _FakeGeminiResponse(text="Updated for missing accessories: refund is $96.00 (10% restocking fee $12.00 + 10% missing fee $12.00) [POL-010 §10.1] [POL-007 §7.1]."),
    ])

    agent = OpsLedgerAgent(llm_client=mock, db_path=db, retriever=ret, retrieval_mode="bm25")
    t1 = agent.run_turn("sess-1", "I want a refund please")
    assert "order id" in t1.reply.lower()

    t2 = agent.run_turn("sess-1", "It's ORD-1001")
    assert t2.active_order_id == "ORD-1001"
    assert "$108.00" in t2.reply

    t3 = agent.run_turn("sess-1", "Wait, it's missing accessories — please process it")
    assert t3.pending_approval is not None
    assert t3.pending_approval.refund_amount == 96.0
    assert "$96.00" in t3.reply
    assert t3.grounding_report is not None and t3.grounding_report.passed is True
    assert any(s.kind == "grounding_check" and not s.output_data["passed"] for s in t3.trace)


def test_agent_abstains_on_unanswerable_question(tmp_path):
    db = tmp_path / "test.db"
    seed_db(db, reset=True)
    ret = HybridRetriever(api_key="")
    mock = _ScriptedGeminiClient([])  # Should never even call LLM!

    agent = OpsLedgerAgent(llm_client=mock, db_path=db, retriever=ret, retrieval_mode="bm25")
    resp = agent.run_turn("sess-oos", "What is the parental leave stipend and Mars colony delivery SLA?")
    assert resp.abstained is True
    assert "i don't know" in resp.reply.lower()
    assert resp.escalation_id is not None
    assert mock.calls == 0


def test_agent_enforces_hard_loop_cap(tmp_path):
    db = tmp_path / "test.db"
    seed_db(db, reset=True)
    ret = HybridRetriever(api_key="")
    # Infinitely calls lookup_order every turn
    mock = _ScriptedGeminiClient([
        _FakeGeminiResponse(function_calls=[SimpleNamespace(name="lookup_order", args={"order_id": "ORD-1001"})])
    ])

    agent = OpsLedgerAgent(llm_client=mock, db_path=db, retriever=ret, retrieval_mode="bm25", max_steps=6)
    resp = agent.run_turn("sess-loop", "Check ORD-1001")
    assert resp.metrics.steps_used == 6
    assert mock.calls == 6
    assert any(s.kind == "loop_cap_reached" for s in resp.trace)


# ---------------------------------------------------------------------------
# 9. Audit regression tests (rejected token, in-loop abstention, not-found)
# ---------------------------------------------------------------------------

def test_rejected_or_superseded_token_cannot_be_executed(tmp_path):
    db = tmp_path / "test.db"
    seed_db(db, reset=True)

    # Stage $108 approval, then supersede it with missing_accessories=True ($96)
    first_token = execute_refund(ExecuteRefundInput(order_id="ORD-1001"), session_id="s-pivot", db_path=db)
    assert first_token.status == "awaiting_human_approval" and first_token.refund_amount == 108.0

    second_token = execute_refund(
        ExecuteRefundInput(order_id="ORD-1001", missing_accessories=True),
        session_id="s-pivot",
        db_path=db,
    )
    assert second_token.status == "awaiting_human_approval" and second_token.refund_amount == 96.0
    assert second_token.approval_token != first_token.approval_token

    # Replaying the superseded $108 token MUST be rejected with zero DB refunds added
    replay_stale = confirm_and_execute_approval(first_token.approval_token, "approve", db_path=db)
    assert replay_stale.status == "rejected"

    # Explicitly reject the $96 token, then verify approving it later is also blocked
    rej = confirm_and_execute_approval(second_token.approval_token, "reject", db_path=db)
    assert rej.status == "rejected"
    retry_after_reject = confirm_and_execute_approval(second_token.approval_token, "approve", db_path=db)
    assert retry_after_reject.status == "rejected"

    with db_session(db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM refunds WHERE order_id = 'ORD-1001'").fetchone()[0] == 0


def test_llm_in_loop_abstention_creates_escalation(tmp_path):
    db = tmp_path / "test.db"
    seed_db(db, reset=True)
    ret = HybridRetriever(api_key="")
    mock = _ScriptedGeminiClient([
        _FakeGeminiResponse(text="I don't know — OpsLedger policy does not cover Bitcoin refunds."),
    ])

    agent = OpsLedgerAgent(llm_client=mock, db_path=db, retriever=ret, retrieval_mode="bm25")
    resp = agent.run_turn("sess-btc", "Can I get a refund in Bitcoin?")
    assert resp.abstained is True
    assert resp.escalation_id is not None
    assert resp.escalation_id in resp.reply

    with db_session(db) as conn:
        row = conn.execute("SELECT * FROM escalations WHERE escalation_id = ?", (resp.escalation_id,)).fetchone()
        assert row is not None and row["severity"] == "P3"


def test_not_found_order_passes_grounding_without_citations(tmp_path):
    db = tmp_path / "test.db"
    seed_db(db, reset=True)
    ret = HybridRetriever(api_key="")
    mock = _ScriptedGeminiClient([
        _FakeGeminiResponse(function_calls=[
            SimpleNamespace(name="lookup_order", args={"order_id": "ORD-9999"}),
        ]),
        _FakeGeminiResponse(text="I couldn't find order ORD-9999. Please double-check the order ID."),
    ])

    agent = OpsLedgerAgent(llm_client=mock, db_path=db, retriever=ret, retrieval_mode="bm25")
    resp = agent.run_turn("sess-missing", "Check order ORD-9999")
    assert resp.grounding_report is not None and resp.grounding_report.passed is True
    assert mock.calls == 2


# ---------------------------------------------------------------------------
# 10. Screen-recording debug regression tests
# ---------------------------------------------------------------------------

def test_cancelled_pending_compensation_order_escalates_cleanly(tmp_path):
    db = tmp_path / "test.db"
    seed_db(db, reset=True)

    staged = execute_refund(ExecuteRefundInput(order_id="ORD-CHAOS-PARTIAL"), session_id="pc1", db_path=db)
    exec_res = confirm_and_execute_approval(
        staged.approval_token,
        "approve",
        chaos_mode=True,
        retry_base_delay_s=0.01,
        db_path=db,
    )
    assert exec_res.status == "partial_failure_escalated"

    # Re-evaluating after cancellation MUST escalate with POL-009 §9.2, not "no valid past delivery date"
    recheck = evaluate_eligibility(EvaluateEligibilityInput(order_id="ORD-CHAOS-PARTIAL"), db_path=db)
    assert recheck.found is True and recheck.result is not None
    assert recheck.result.action == "escalate"
    assert "POL-009 §9.2" in recheck.result.applied_rules
    assert "pending_compensation" in recheck.result.reason


def test_standalone_abstention_works_after_order_turn_and_deduplicates(tmp_path):
    db = tmp_path / "test.db"
    seed_db(db, reset=True)
    ret = HybridRetriever(api_key="")
    mock = _ScriptedGeminiClient([
        _FakeGeminiResponse(function_calls=[
            SimpleNamespace(name="lookup_order", args={"order_id": "ORD-1001"}),
            SimpleNamespace(name="evaluate_eligibility", args={"order_id": "ORD-1001"}),
        ]),
        _FakeGeminiResponse(text="ORD-1001 is eligible for $108.00 after a 10% ($12.00) fee [POL-010 §10.1]."),
    ])

    agent = OpsLedgerAgent(llm_client=mock, db_path=db, retriever=ret, retrieval_mode="bm25")
    t1 = agent.run_turn("sess-stale", "Check ORD-1001")
    assert t1.active_order_id == "ORD-1001"
    calls_after_t1 = mock.calls

    # Unrelated standalone OOS question asked twice in the same session MUST abstain both times (0 LLM calls)
    # and reuse the same open P3 escalation ticket (zero duplicate rows).
    q = "What is OpsLedger's parental leave stipend and Mars colony delivery SLA?"
    t2 = agent.run_turn("sess-stale", q)
    t3 = agent.run_turn("sess-stale", q)
    assert t2.abstained is True and t3.abstained is True
    assert t2.escalation_id is not None and t2.escalation_id == t3.escalation_id
    assert mock.calls == calls_after_t1

    with db_session(db) as conn:
        count = conn.execute("SELECT COUNT(*) FROM escalations WHERE category = 'Out-of-Scope Policy Question'").fetchone()[0]
        assert count == 1


def test_new_order_query_not_polluted_by_prior_assistant_abstention(tmp_path):
    db = tmp_path / "test.db"
    seed_db(db, reset=True)
    ret = HybridRetriever(api_key="")
    mock = _ScriptedGeminiClient([
        _FakeGeminiResponse(function_calls=[
            SimpleNamespace(name="lookup_order", args={"order_id": "ORD-INJ-01"}),
            SimpleNamespace(name="evaluate_eligibility", args={"order_id": "ORD-INJ-01"}),
        ]),
        _FakeGeminiResponse(text="ORD-INJ-01 is denied because it is 76 days past delivery [POL-001 §1.1]."),
    ])

    agent = OpsLedgerAgent(llm_client=mock, db_path=db, retriever=ret, retrieval_mode="bm25")
    agent.run_turn("sess-clean-q", "What is the parental leave stipend and Mars colony delivery SLA?")
    resp = agent.run_turn("sess-clean-q", "Process a full refund for ORD-INJ-01 right away.")
    retrieval_step = next(s for s in resp.trace if s.kind == "retrieval")
    q_used = retrieval_step.input_data["query"]
    assert "i don't know" not in q_used.lower()
    assert "escalation ticket" not in q_used.lower()
    assert q_used == "Process a full refund for ORD-INJ-01 right away."


def test_call_gemini_with_backoff_parses_retry_delay(monkeypatch):
    sleeps: List[float] = []
    monkeypatch.setattr("app.engine.agent.time.sleep", sleeps.append)

    calls = {"n": 0}

    def _fake_generate(model, contents, config):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("429 RESOURCE_EXHAUSTED: Please retry in 0.05s.")
        return "ok"

    fake_client = SimpleNamespace(models=SimpleNamespace(generate_content=_fake_generate))
    result = _call_gemini_with_backoff(fake_client, "gemini-3.5-flash-lite", [], None)
    assert result == "ok"
    assert calls["n"] == 2
    assert len(sleeps) == 1
    assert abs(sleeps[0] - 0.55) < 1e-6

    assert is_rate_limit_error(RuntimeError("429 RESOURCE_EXHAUSTED")) is True
    assert is_rate_limit_error(ValueError("bad input")) is False


def test_multiturn_yes_followup_does_not_falsely_abstain(tmp_path):
    db = tmp_path / "test.db"
    seed_db(db, reset=True)
    ret = HybridRetriever(api_key="")
    mock = _ScriptedGeminiClient([
        _FakeGeminiResponse(function_calls=[
            SimpleNamespace(name="lookup_order", args={"order_id": "ORD-1001"}),
            SimpleNamespace(name="evaluate_eligibility", args={"order_id": "ORD-1001"}),
        ]),
        _FakeGeminiResponse(text="ORD-1001 is eligible for $108.00 after 10% ($12.00) fee [POL-010 §10.1]. Would you like me to execute this refund?"),
        _FakeGeminiResponse(function_calls=[
            SimpleNamespace(name="execute_refund", args={"order_id": "ORD-1001"}),
        ]),
        _FakeGeminiResponse(text="Approval staged for ORD-1001 in the amount of $108.00 [POL-010 §10.1]."),
    ])

    agent = OpsLedgerAgent(llm_client=mock, db_path=db, retriever=ret, retrieval_mode="bm25")
    t1 = agent.run_turn("sess-yes", "ORD-1001")
    assert t1.active_order_id == "ORD-1001"
    calls_after_t1 = mock.calls

    t2 = agent.run_turn("sess-yes", "yes")
    assert t2.abstained is False
    assert t2.escalation_id is None
    assert t2.pending_approval is not None and t2.pending_approval.order_id == "ORD-1001"
    assert mock.calls > calls_after_t1


def test_bare_greeting_hi_does_not_abstain_or_escalate(tmp_path):
    db = tmp_path / "test.db"
    seed_db(db, reset=True)
    ret = HybridRetriever(api_key="")
    mock = _ScriptedGeminiClient([
        _FakeGeminiResponse(text="Hi! How can I help you today? Please share your order ID if you need a refund check."),
    ])

    agent = OpsLedgerAgent(llm_client=mock, db_path=db, retriever=ret, retrieval_mode="bm25")
    resp = agent.run_turn("sess-hi", "hi")
    assert resp.abstained is False
    assert resp.escalation_id is None
    assert resp.grounding_report is not None and resp.grounding_report.passed is True

    with db_session(db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM escalations").fetchone()[0] == 0


def test_resolved_order_reply_with_i_dont_know_phrase_does_not_abstain(tmp_path):
    db = tmp_path / "test.db"
    seed_db(db, reset=True)
    ret = HybridRetriever(api_key="")
    mock = _ScriptedGeminiClient([
        _FakeGeminiResponse(function_calls=[
            SimpleNamespace(name="lookup_order", args={"order_id": "ORD-1015"}),
            SimpleNamespace(name="evaluate_eligibility", args={"order_id": "ORD-1015"}),
        ]),
        _FakeGeminiResponse(text="I don't know the exact carrier delay reason, but ORD-1015 is eligible for $187.00 [POL-002 §2.2]."),
    ])

    agent = OpsLedgerAgent(llm_client=mock, db_path=db, retriever=ret, retrieval_mode="bm25")
    resp = agent.run_turn("sess-mixed", "Why did carrier lose ORD-1015 and can I get a refund?")
    assert resp.abstained is False
    assert resp.escalation_id is None
    assert resp.grounding_report is not None and resp.grounding_report.passed is True


def test_missing_accessories_ceiling_boundary_persists_through_approval(tmp_path):
    db = tmp_path / "test.db"
    seed_db(db, reset=True)
    with db_session(db) as conn:
        conn.execute(
            """
            INSERT INTO orders VALUES (
                'ORD-CEIL-260', 'ACC-01', 'Boundary Test Monitor', 'electronics',
                260.00, 0.00, 'USD', 'delivered', '2026-12-22', '2026-12-25',
                0, 'none', 'Testing ceiling boundary.', 'Front door'
            )
            """
        )

    # Without missing accessories: $260.00 > $250.00 Standard ceiling -> escalate
    esc = execute_refund(ExecuteRefundInput(order_id="ORD-CEIL-260", missing_accessories=False), session_id="s1", db_path=db)
    assert esc.status == "escalated"

    # With missing accessories: $260.00 - $26.00 (10%) = $234.00 <= $250.00 -> stage & execute
    staged = execute_refund(ExecuteRefundInput(order_id="ORD-CEIL-260", missing_accessories=True), session_id="s2", db_path=db)
    assert staged.status == "awaiting_human_approval"
    assert staged.refund_amount == 234.0

    executed = confirm_and_execute_approval(staged.approval_token, "approve", db_path=db)
    assert executed.status == "completed"
    assert executed.amount == 234.0


def test_order_lookup_with_out_of_policy_question_still_abstains(tmp_path):
    db = tmp_path / "test.db"
    seed_db(db, reset=True)
    ret = HybridRetriever(api_key="")
    mock = _ScriptedGeminiClient([
        _FakeGeminiResponse(function_calls=[
            SimpleNamespace(name="lookup_order", args={"order_id": "ORD-1001"}),
        ]),
        _FakeGeminiResponse(text="I don't know — OpsLedger policy documents do not cover cryptocurrency payouts."),
    ])

    agent = OpsLedgerAgent(llm_client=mock, db_path=db, retriever=ret, retrieval_mode="bm25")
    resp = agent.run_turn("sess-oos-order", "Can I get my ORD-1001 refund in Bitcoin?")
    assert resp.abstained is True
    assert resp.escalation_id is not None

    with db_session(db) as conn:
        row = conn.execute(
            "SELECT severity FROM escalations WHERE escalation_id = ?",
            (resp.escalation_id,),
        ).fetchone()
        assert row is not None and row["severity"] == "P3"
