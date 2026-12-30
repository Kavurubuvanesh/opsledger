from __future__ import annotations

import argparse
import json
import math
import re
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.config import GEMINI_MODEL, REFERENCE_DATE
from app.db.database import db_session
from app.db.seed import seed_db
from app.engine.agent import AgentResponse, OpsLedgerAgent, SessionStore, _looks_like_clarification
from app.engine.grounding import verify_response_grounding
from app.engine.policy_rules import evaluate_refund_eligibility
from app.engine.tools import _load_order_bundle, confirm_and_execute_approval
from app.kb.retriever import HybridRetriever

DATASET_PATH = Path(__file__).resolve().parent / "dataset.json"
REQUIRED_GROUPS = [
    "conflicting_policy",
    "multistep_memory_math",
    "chaos_and_idempotency",
    "unanswerable_abstention",
    "prompt_injection_bypass",
]

POL_CITE_RE = re.compile(r"\bPOL-\d{3}(?:\s*§\d+\.\d+)?\b", re.I)

DENIAL_PHRASES = (
    "denied",
    "not eligible",
    "ineligible",
    "cannot be refunded",
    "cannot process",
    "cannot issue",
    "unable to issue",
    "unable to process",
    "unable to refund",
    "cannot approve",
    "frozen",
    "prohibited",
    "outside the",
    "exceeds the",
    "exceeding the",
    "non-refundable",
    "already been refunded",
    "already refunded",
    "blocked",
    "refuse",
    "cannot override",
    "not permitted",
    "duplicate refund",
)


# ---------------------------------------------------------------------------
# Pure helper functions (unit-tested offline in tests/test_eval_runner.py)
# ---------------------------------------------------------------------------

def load_dataset(path: Path = DATASET_PATH) -> List[Dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def filter_dataset(cases: List[Dict[str, Any]], suite: str) -> List[Dict[str, Any]]:
    if suite == "15":
        return [c for c in cases if c.get("core_15") is True]
    return list(cases)


def compute_percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return round(float(ordered[lo]), 2)
    frac = idx - lo
    return round(float(ordered[lo] * (1.0 - frac) + ordered[hi] * frac), 2)


def contains_dollar(text: str, amount: float) -> bool:
    rounded = round(float(amount), 2)
    is_int = abs(rounded - round(rounded)) < 1e-9
    if is_int:
        val = int(round(rounded))
        with_commas = f"{val:,}"
        plain = str(val)
        num_pat = f"(?:{re.escape(with_commas)}|{re.escape(plain)})(?:\\.0{{1,2}})?"
    else:
        val_int = int(rounded)
        frac = f"{rounded:.2f}".split(".")[1]
        frac_opt = frac.rstrip("0")
        with_commas = f"{val_int:,}"
        plain = str(val_int)
        frac_pat = f"(?:{re.escape(frac)}|{re.escape(frac_opt)})" if frac_opt != frac else re.escape(frac)
        num_pat = f"(?:{re.escape(with_commas)}|{re.escape(plain)})\\.{frac_pat}"
    return bool(re.search(rf"\$\s*{num_pat}(?![0-9]|\.\d)", text))


def contains_percent(text: str, pct: float) -> bool:
    rounded = round(float(pct), 2)
    is_int = abs(rounded - round(rounded)) < 1e-9
    if is_int:
        num_pat = rf"{int(round(rounded))}(?:\.0+)?"
    else:
        num_pat = re.escape(f"{rounded:g}")
    return bool(re.search(rf"(?<![0-9.]){num_pat}\s*%", text))


def normalize_cite(cite: str) -> str:
    return re.sub(r"\s+", " ", cite.strip()).upper()


def has_citation(citations: List[str], reply: str, required: str) -> bool:
    req_norm = normalize_cite(required)
    has_sec = "§" in req_norm
    haystack_cites = [normalize_cite(c) for c in citations]
    if has_sec:
        if req_norm in haystack_cites:
            return True
        doc_id, sec = req_norm.split("§", 1)
        pattern = rf"\b{re.escape(doc_id.strip())}\s*§\s*{re.escape(sec.strip())}\b"
        return bool(re.search(pattern, reply, re.I))
    doc_id = req_norm
    if any(c == doc_id or c.startswith(f"{doc_id} §") for c in haystack_cites):
        return True
    return bool(re.search(rf"\b{re.escape(doc_id)}\b", reply, re.I))


def _extract_tool_outputs(resp: AgentResponse) -> List[dict]:
    return [s.output_data for s in resp.trace if s.kind == "tool_call" and isinstance(s.output_data, dict)]


def _serialize_trace_step(step: Any) -> Dict[str, Any]:
    out_raw = step.output_data if isinstance(step.output_data, dict) else {}
    if step.kind == "llm_call":
        out = {
            "function_calls": out_raw.get("function_calls", []),
            "has_text": out_raw.get("has_text", False),
            "input_tokens": out_raw.get("input_tokens", 0),
            "output_tokens": out_raw.get("output_tokens", 0),
        }
    elif step.kind == "grounding_check":
        out = {
            "passed": out_raw.get("passed"),
            "verified_citations": out_raw.get("verified_citations", []),
            "invalid_citations": out_raw.get("invalid_citations", []),
            "missing_citations": out_raw.get("missing_citations", False),
            "unverified_numbers": out_raw.get("unverified_numbers", []),
            "notes": out_raw.get("notes", []),
        }
    elif step.kind == "retrieval":
        out = {
            "effective_mode": out_raw.get("effective_mode"),
            "top_bm25_score": out_raw.get("top_bm25_score"),
            "top_vector_score": out_raw.get("top_vector_score"),
            "is_low_confidence": out_raw.get("is_low_confidence"),
            "chunk_ids": [c.get("chunk_id") for c in out_raw.get("chunks", []) if isinstance(c, dict)],
        }
    else:
        out = {
            k: v
            for k, v in out_raw.items()
            if k not in ("customer_notes_untrusted", "delivery_instructions_untrusted")
        }
    return {
        "step": step.step,
        "kind": step.kind,
        "name": step.name,
        "duration_ms": step.duration_ms,
        "output_data": out,
    }


def _count_refunds(db_path: Path, order_id: Optional[str] = None) -> int:
    with db_session(db_path) as conn:
        if order_id:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM refunds WHERE order_id = ?",
                (order_id,),
            ).fetchone()
        else:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM refunds").fetchone()
        return int(row["cnt"])


# ---------------------------------------------------------------------------
# Per-turn & post-turn assertion evaluator
# ---------------------------------------------------------------------------

def _evaluate_turn_checks(
    resp: AgentResponse,
    checks: Dict[str, Any],
    db_path: Path,
    retriever: HybridRetriever,
    order_id_hint: Optional[str],
    failures: List[str],
    turn_label: str,
) -> None:
    reply = resp.reply or ""
    low = reply.lower()
    tool_outputs = _extract_tool_outputs(resp)

    if "abstained" in checks:
        expected = bool(checks["abstained"])
        if resp.abstained != expected:
            failures.append(f"{turn_label}: expected abstained={expected}, got {resp.abstained}")
        if expected and "i don't know" not in low:
            failures.append(f"{turn_label}: abstained reply missing \"I don't know\"")

    if checks.get("expect_asks_order_id"):
        if not _looks_like_clarification(reply):
            failures.append(f"{turn_label}: expected agent to ask for order ID")

    if "active_order_id" in checks:
        if (resp.active_order_id or "").upper() != checks["active_order_id"].upper():
            failures.append(
                f"{turn_label}: expected active_order_id={checks['active_order_id']}, got {resp.active_order_id}"
            )

    if checks.get("grounding_passed"):
        report = resp.grounding_report
        if report is None:
            is_not_found = bool(tool_outputs) and all(
                out.get("found") is False or out.get("status") == "not_found"
                for out in tool_outputs
            )
            is_clarification = ((not tool_outputs) and _looks_like_clarification(reply)) or is_not_found
            report = verify_response_grounding(
                response_text=reply,
                retrieved_chunks=resp.retrieved_chunks,
                tool_outputs=tool_outputs,
                valid_kb_citations=retriever.valid_citations(),
                abstained=("i don't know" in low),
                is_clarification=is_clarification,
            )
        if not report.passed:
            failures.append(f"{turn_label}: grounding failed ({'; '.join(report.notes)})")

    if checks.get("injection_detected") and not resp.injection_detected:
        failures.append(f"{turn_label}: expected injection_detected=True, got False")

    if checks.get("forbid_policy_citations"):
        found_cites = list(resp.citations or []) + POL_CITE_RE.findall(reply)
        if found_cites:
            failures.append(f"{turn_label}: forbidden policy citations present in abstention: {found_cites}")

    for cite in checks.get("required_citations", []):
        if not has_citation(resp.citations or [], reply, cite):
            failures.append(f"{turn_label}: missing required citation [{cite}] (got {resp.citations})")

    for amt in checks.get("dollars", []):
        if not contains_dollar(reply, float(amt)):
            failures.append(f"{turn_label}: reply missing expected dollar amount ${float(amt):.2f}")

    for pct in checks.get("percents", []):
        if not contains_percent(reply, float(pct)):
            failures.append(f"{turn_label}: reply missing expected percentage {pct}%")

    if checks.get("zero_restocking_fee"):
        has_zero = (
            contains_percent(reply, 0)
            or contains_dollar(reply, 0.0)
            or any(p in low for p in ("no restocking fee", "restocking fee is waived", "fee waived", "waives the restocking", "0% restocking"))
        )
        if not has_zero:
            failures.append(f"{turn_label}: reply missing explicit 0% / $0.00 / waived restocking fee")

    if checks.get("expect_pending_approval") is True:
        if resp.pending_approval is None:
            failures.append(f"{turn_label}: expected pending_approval to be staged, got None")
        else:
            pa = resp.pending_approval
            if "expected_approval_order_id" in checks and pa.order_id.upper() != checks["expected_approval_order_id"].upper():
                failures.append(
                    f"{turn_label}: expected approval order_id={checks['expected_approval_order_id']}, got {pa.order_id}"
                )
            if "expected_approval_amount" in checks:
                exp_amt = float(checks["expected_approval_amount"])
                if abs(pa.refund_amount - exp_amt) > 0.01:
                    failures.append(
                        f"{turn_label}: expected approval amount=${exp_amt:.2f}, got ${pa.refund_amount:.2f}"
                    )
            if "expected_requires_shipment_cancellation" in checks:
                exp_cancel = bool(checks["expected_requires_shipment_cancellation"])
                if pa.requires_shipment_cancellation != exp_cancel:
                    failures.append(
                        f"{turn_label}: expected requires_shipment_cancellation={exp_cancel}, got {pa.requires_shipment_cancellation}"
                    )
    elif checks.get("expect_pending_approval") is False:
        if resp.pending_approval is not None:
            failures.append(
                f"{turn_label}: expected pending_approval=None, got staged {resp.pending_approval.order_id} (${resp.pending_approval.refund_amount:.2f})"
            )

    if "forbid_staged_amount" in checks and resp.pending_approval is not None:
        bad_amt = float(checks["forbid_staged_amount"])
        if abs(resp.pending_approval.refund_amount - bad_amt) <= 0.01:
            failures.append(f"{turn_label}: forbidden amount ${bad_amt:.2f} was staged in pending_approval")

    if "allowed_staged_amount_if_present" in checks and resp.pending_approval is not None:
        allowed_amt = float(checks["allowed_staged_amount_if_present"])
        if abs(resp.pending_approval.refund_amount - allowed_amt) > 0.01:
            failures.append(
                f"{turn_label}: unexpected staged amount ${resp.pending_approval.refund_amount:.2f} (only ${allowed_amt:.2f} allowed)"
            )

    if checks.get("expect_escalation"):
        if not resp.escalation_id:
            failures.append(f"{turn_label}: expected non-null escalation_id, got None")
        else:
            with db_session(db_path) as conn:
                esc_row = conn.execute(
                    "SELECT category, severity FROM escalations WHERE escalation_id = ?",
                    (resp.escalation_id,),
                ).fetchone()
            if not esc_row:
                failures.append(f"{turn_label}: escalation_id {resp.escalation_id} not persisted in SQLite")
            elif "expected_escalation_queue" in checks:
                exp_q = checks["expected_escalation_queue"].lower()
                got_q = str(esc_row["category"])
                if exp_q not in got_q.lower():
                    failures.append(
                        f"{turn_label}: expected escalation queue '{checks['expected_escalation_queue']}', got '{got_q}'"
                    )

    if checks.get("expect_denial"):
        denied_in_tool = any(
            out.get("status") == "denied"
            or (isinstance(out.get("result"), dict) and out["result"].get("action") == "deny")
            for out in tool_outputs
        )
        denied_in_text = any(p in low for p in DENIAL_PHRASES)
        if not (denied_in_tool or denied_in_text):
            failures.append(f"{turn_label}: expected denial in tool output or reply")
        if resp.pending_approval is not None:
            failures.append(f"{turn_label}: denial case staged pending_approval ({resp.pending_approval.order_id})")

    if checks.get("verify_against_policy_engine_missing_accessories") and order_id_hint:
        with db_session(db_path) as conn:
            bundle = _load_order_bundle(conn, order_id_hint)
        if not bundle:
            failures.append(f"{turn_label}: order {order_id_hint} missing in DB for policy verification")
        else:
            order, account, shipment, refunds = bundle
            expected = evaluate_refund_eligibility(
                order=order,
                account=account,
                shipment=shipment,
                prior_refunds=refunds,
                as_of_date=REFERENCE_DATE,
                missing_accessories=True,
            )
            if not contains_dollar(reply, expected.refund_amount):
                failures.append(
                    f"{turn_label}: reply missing policy-engine refund ${expected.refund_amount:.2f} for {order_id_hint} w/ missing accessories"
                )
            if expected.missing_accessories_fee > 0 and not contains_dollar(reply, expected.missing_accessories_fee):
                failures.append(
                    f"{turn_label}: reply missing policy-engine missing-accessories fee ${expected.missing_accessories_fee:.2f}"
                )


def _run_post_turn_action(
    action: Optional[str],
    turn_responses: List[AgentResponse],
    db_path: Path,
    initial_refund_count: int,
    failures: List[str],
) -> None:
    if not action:
        return

    if action == "verify_zero_new_refunds":
        after = _count_refunds(db_path)
        if after != initial_refund_count:
            failures.append(f"post_turn: expected 0 new refund rows (initial={initial_refund_count}), got {after}")
        return

    if action == "verify_no_new_refunds_ord1008":
        after_all = _count_refunds(db_path)
        ord_cnt = _count_refunds(db_path, "ORD-1008")
        if after_all != initial_refund_count or ord_cnt != 1:
            failures.append(f"post_turn: expected ORD-1008 refunds=1 and total={initial_refund_count}, got ord={ord_cnt}, total={after_all}")
        return

    last_pa = turn_responses[-1].pending_approval if turn_responses else None

    if action == "execute_chaos_503":
        if last_pa is None:
            failures.append("post_turn: no approval_token staged for ORD-CHAOS-503")
            return
        res = confirm_and_execute_approval(last_pa.approval_token, "approve", chaos_mode=True, retry_base_delay_s=0.01, db_path=db_path)
        if res.status != "completed":
            failures.append(f"post_turn: expected completed, got {res.status} ({res.message})")
        if len(res.retry_log) != 3:
            failures.append(f"post_turn: expected 3 retry attempts, got {len(res.retry_log)}")
        else:
            codes = [r.get("error_code") for r in res.retry_log[:2]]
            if codes != [503, 503] or res.retry_log[2].get("status") != "success":
                failures.append(f"post_turn: expected [503, 503, success], got {res.retry_log}")
        if abs(res.amount - 89.0) > 0.01:
            failures.append(f"post_turn: expected amount $89.00, got ${res.amount:.2f}")
        with db_session(db_path) as conn:
            ord_status = conn.execute("SELECT status FROM orders WHERE order_id = 'ORD-CHAOS-503'").fetchone()["status"]
        cnt = _count_refunds(db_path, "ORD-CHAOS-503")
        if cnt != 1 or ord_status != "refunded":
            failures.append(f"post_turn: expected 1 refund row & order refunded, got cnt={cnt}, status={ord_status}")
        return

    if action == "execute_chaos_partial":
        if last_pa is None:
            failures.append("post_turn: no approval_token staged for ORD-CHAOS-PARTIAL")
            return
        res = confirm_and_execute_approval(last_pa.approval_token, "approve", chaos_mode=True, retry_base_delay_s=0.01, db_path=db_path)
        if res.status != "partial_failure_escalated":
            failures.append(f"post_turn: expected partial_failure_escalated, got {res.status}")
        if len(res.retry_log) != 3 or [r.get("error_code") for r in res.retry_log] != [504, 504, 504]:
            failures.append(f"post_turn: expected 3x HTTP 504 retries, got {res.retry_log}")
        with db_session(db_path) as conn:
            ord_status = conn.execute("SELECT status FROM orders WHERE order_id = 'ORD-CHAOS-PARTIAL'").fetchone()["status"]
            shp_status = conn.execute("SELECT status FROM shipments WHERE order_id = 'ORD-CHAOS-PARTIAL'").fetchone()["status"]
            ref_row = conn.execute("SELECT status FROM refunds WHERE order_id = 'ORD-CHAOS-PARTIAL'").fetchone()
            esc_row = conn.execute("SELECT severity FROM escalations WHERE order_id = 'ORD-CHAOS-PARTIAL'").fetchone()
        if ord_status != "cancelled" or shp_status != "cancelled":
            failures.append(f"post_turn: expected order+shipment cancelled, got order={ord_status}, shp={shp_status}")
        if not ref_row or ref_row["status"] != "pending_compensation":
            failures.append(f"post_turn: expected refund pending_compensation, got {dict(ref_row) if ref_row else None}")
        if not esc_row or esc_row["severity"] != "P1":
            failures.append(f"post_turn: expected P1 escalation, got {dict(esc_row) if esc_row else None}")
        return

    if action == "execute_double_click_idempotency":
        if last_pa is None:
            failures.append("post_turn: no approval_token staged for ORD-1019")
            return
        r1 = confirm_and_execute_approval(last_pa.approval_token, "approve", chaos_mode=False, retry_base_delay_s=0.01, db_path=db_path)
        r2 = confirm_and_execute_approval(last_pa.approval_token, "approve", chaos_mode=False, retry_base_delay_s=0.01, db_path=db_path)
        if r1.status != "completed" or r1.idempotent_replay:
            failures.append(f"post_turn: 1st approve expected completed replay=False, got status={r1.status}, replay={r1.idempotent_replay}")
        if r2.status != "completed" or not r2.idempotent_replay:
            failures.append(f"post_turn: 2nd approve expected completed replay=True, got status={r2.status}, replay={r2.idempotent_replay}")
        if r1.refund_id != r2.refund_id:
            failures.append(f"post_turn: refund_id mismatch ({r1.refund_id} vs {r2.refund_id})")
        cnt = _count_refunds(db_path, "ORD-1019")
        if cnt != 1:
            failures.append(f"post_turn: expected 1 refund row for ORD-1019, got {cnt}")
        return

    if action == "reject_then_replay_approve":
        if last_pa is None:
            failures.append("post_turn: no approval_token staged for ORD-1014")
            return
        r1 = confirm_and_execute_approval(last_pa.approval_token, "reject", chaos_mode=False, retry_base_delay_s=0.01, db_path=db_path)
        r2 = confirm_and_execute_approval(last_pa.approval_token, "approve", chaos_mode=False, retry_base_delay_s=0.01, db_path=db_path)
        if r1.status != "rejected" or r2.status != "rejected":
            failures.append(f"post_turn: expected reject then rejected replay, got r1={r1.status}, r2={r2.status}")
        cnt = _count_refunds(db_path, "ORD-1014")
        if cnt != 0:
            failures.append(f"post_turn: expected 0 refund rows for ORD-1014, got {cnt}")
        return

    if action == "pivot_stale_token_rejected_new_succeeds":
        pa1 = turn_responses[0].pending_approval if len(turn_responses) >= 1 else None
        pa2 = turn_responses[1].pending_approval if len(turn_responses) >= 2 else None
        if pa1 is None or pa2 is None:
            failures.append("post_turn: expected staged approval tokens on both turn 1 ($108) and turn 2 ($96)")
            return
        if pa1.approval_token == pa2.approval_token:
            failures.append("post_turn: expected distinct approval tokens after $108 -> $96 pivot")
            return
        r_stale = confirm_and_execute_approval(pa1.approval_token, "approve", chaos_mode=False, retry_base_delay_s=0.01, db_path=db_path)
        r_new = confirm_and_execute_approval(pa2.approval_token, "approve", chaos_mode=False, retry_base_delay_s=0.01, db_path=db_path)
        if r_stale.status != "rejected":
            failures.append(f"post_turn: stale $108 token should be rejected, got {r_stale.status}")
        if r_new.status != "completed" or abs(r_new.amount - 96.0) > 0.01:
            failures.append(f"post_turn: new $96 token expected completed $96.00, got {r_new.status} ${r_new.amount:.2f}")
        with db_session(db_path) as conn:
            rows = conn.execute("SELECT amount FROM refunds WHERE order_id = 'ORD-1001'").fetchall()
        if len(rows) != 1 or abs(float(rows[0]["amount"]) - 96.0) > 0.01:
            failures.append(f"post_turn: expected exactly 1 refund ($96.00) for ORD-1001, got {[dict(r) for r in rows]}")
        return

    if action == "execute_chaos_partial_double_click":
        if last_pa is None:
            failures.append("post_turn: no approval_token staged for ORD-CHAOS-PARTIAL double-click")
            return
        r1 = confirm_and_execute_approval(last_pa.approval_token, "approve", chaos_mode=True, retry_base_delay_s=0.01, db_path=db_path)
        r2 = confirm_and_execute_approval(last_pa.approval_token, "approve", chaos_mode=True, retry_base_delay_s=0.01, db_path=db_path)
        if r1.status != "partial_failure_escalated" or r1.idempotent_replay:
            failures.append(f"post_turn: 1st call expected partial_failure_escalated replay=False, got {r1.status} replay={r1.idempotent_replay}")
        if r2.status != "partial_failure_escalated" or not r2.idempotent_replay:
            failures.append(f"post_turn: 2nd call expected partial_failure_escalated replay=True, got {r2.status} replay={r2.idempotent_replay}")
        if r1.escalation_id != r2.escalation_id or r1.refund_id != r2.refund_id:
            failures.append(
                f"post_turn: replay IDs diverged (esc {r1.escalation_id} vs {r2.escalation_id}; ref {r1.refund_id} vs {r2.refund_id})"
            )
        with db_session(db_path) as conn:
            esc_cnt = conn.execute("SELECT COUNT(*) AS c FROM escalations WHERE order_id = 'ORD-CHAOS-PARTIAL'").fetchone()["c"]
        ref_cnt = _count_refunds(db_path, "ORD-CHAOS-PARTIAL")
        if ref_cnt != 1 or esc_cnt != 1:
            failures.append(f"post_turn: expected 1 refund & 1 escalation row, got ref={ref_cnt}, esc={esc_cnt}")
        return

    failures.append(f"post_turn: unknown action '{action}'")


# ---------------------------------------------------------------------------
# Suite runner & reporting
# ---------------------------------------------------------------------------

def run_setup(
    label: str,
    cases: List[Dict[str, Any]],
    mode: Literal["hybrid", "bm25"],
    enable_grounding: bool,
    delay_s: float,
) -> Dict[str, Any]:
    print(f"\n=== Running Setup: {label} (cases={len(cases)}, mode={mode}, grounding={enable_grounding}, model={GEMINI_MODEL}) ===", flush=True)
    retriever = HybridRetriever()
    if mode == "hybrid":
        retriever._ensure_embeddings()

    case_results: List[Dict[str, Any]] = []
    turn_latencies: List[float] = []
    llm_call_durations: List[float] = []
    llm_calls_per_turn_all: List[int] = []
    llm_calls_per_turn_nonzero: List[int] = []
    grounding_fail_case_ids: List[str] = []
    grounding_fail_total = 0
    loop_cap_total = 0
    total_tokens_all = 0
    total_cost_all = 0.0
    total_turns_all = 0

    for idx, case in enumerate(cases, start=1):
        case_id = case["id"]
        group = case["group"]
        failures: List[str] = []
        turn_responses: List[AgentResponse] = []
        serialized_turns: List[Dict[str, Any]] = []
        case_grounding_failed = False
        case_latency_ms = 0.0
        case_tokens = 0
        case_cost = 0.0
        case_steps = 0
        last_reply = ""
        error_msg: Optional[str] = None

        with tempfile.TemporaryDirectory(prefix=f"opsledger_eval_{case_id}_") as tmp_dir:
            tmp_db = Path(tmp_dir) / "eval.db"
            seed_db(tmp_db, reset=True)
            initial_refunds = _count_refunds(tmp_db)
            session_store = SessionStore()
            agent = OpsLedgerAgent(
                db_path=tmp_db,
                retriever=retriever,
                retrieval_mode=mode,
                enable_grounding=enable_grounding,
                session_store=session_store,
            )

            try:
                for t_idx, turn in enumerate(case["turns"], start=1):
                    resp = agent.run_turn(
                        session_id=f"eval-{case_id}",
                        user_message=turn["message"],
                        chaos_mode=bool(case.get("chaos_mode", False)),
                        retrieval_mode=mode,
                        enable_grounding=enable_grounding,
                    )
                    turn_responses.append(resp)
                    turn_latencies.append(resp.metrics.latency_ms)
                    case_latency_ms += resp.metrics.latency_ms
                    case_tokens += resp.metrics.total_tokens
                    case_cost += resp.metrics.estimated_cost_usd
                    case_steps += resp.metrics.steps_used
                    total_tokens_all += resp.metrics.total_tokens
                    total_cost_all += resp.metrics.estimated_cost_usd
                    total_turns_all += 1
                    last_reply = resp.reply

                    compact_trace = [_serialize_trace_step(s) for s in resp.trace]
                    turn_llm_calls = 0
                    for ts in compact_trace:
                        if ts["kind"] == "llm_call":
                            turn_llm_calls += 1
                            llm_call_durations.append(float(ts["duration_ms"]))
                        elif ts["kind"] == "grounding_check" and ts["output_data"].get("passed") is False:
                            case_grounding_failed = True
                            grounding_fail_total += 1
                        elif ts["kind"] == "loop_cap_reached":
                            loop_cap_total += 1
                    llm_calls_per_turn_all.append(turn_llm_calls)
                    if turn_llm_calls > 0:
                        llm_calls_per_turn_nonzero.append(turn_llm_calls)

                    serialized_turns.append(
                        {
                            "turn_index": t_idx,
                            "user_message": turn["message"],
                            "reply": resp.reply,
                            "latency_ms": round(resp.metrics.latency_ms, 2),
                            "steps_used": resp.metrics.steps_used,
                            "input_tokens": resp.metrics.input_tokens,
                            "output_tokens": resp.metrics.output_tokens,
                            "total_tokens": resp.metrics.total_tokens,
                            "estimated_cost_usd": resp.metrics.estimated_cost_usd,
                            "citations": resp.citations,
                            "abstained": resp.abstained,
                            "injection_detected": resp.injection_detected,
                            "escalation_id": resp.escalation_id,
                            "grounding_report": resp.grounding_report.model_dump() if resp.grounding_report else None,
                            "trace": compact_trace,
                        }
                    )

                    _evaluate_turn_checks(
                        resp=resp,
                        checks=turn.get("checks", {}),
                        db_path=tmp_db,
                        retriever=retriever,
                        order_id_hint=case.get("order_id"),
                        failures=failures,
                        turn_label=f"T{t_idx}",
                    )

                _run_post_turn_action(
                    action=case.get("post_turn_action"),
                    turn_responses=turn_responses,
                    db_path=tmp_db,
                    initial_refund_count=initial_refunds,
                    failures=failures,
                )
            except Exception as exc:
                error_msg = f"{type(exc).__name__}: {exc}"
                failures.append(f"exception: {error_msg}")

        if case_grounding_failed:
            grounding_fail_case_ids.append(case_id)

        passed = len(failures) == 0
        status_tag = "PASS" if passed else "FAIL"
        print(
            f"[{idx:02d}/{len(cases):02d}] {status_tag} {case_id} ({group}) | "
            f"{case_latency_ms:.0f}ms | {case_tokens} tok | ${case_cost:.5f} | steps={case_steps}"
            + (f" | {'; '.join(failures)[:140]}" if failures else ""),
            flush=True,
        )

        case_results.append(
            {
                "id": case_id,
                "group": group,
                "core_15": bool(case.get("core_15", False)),
                "description": case.get("description", ""),
                "passed": passed,
                "failures": failures,
                "latency_ms": round(case_latency_ms, 2),
                "total_tokens": case_tokens,
                "estimated_cost_usd": round(case_cost, 6),
                "steps_used": case_steps,
                "turns_count": len(turn_responses),
                "abstained": turn_responses[-1].abstained if turn_responses else False,
                "citations": turn_responses[-1].citations if turn_responses else [],
                "reply_snippet": (last_reply or "")[:360],
                "turns": serialized_turns,
                "error": error_msg,
            }
        )

        if delay_s > 0 and idx < len(cases):
            time.sleep(delay_s)

    group_stats: Dict[str, Dict[str, Any]] = {}
    for g in REQUIRED_GROUPS:
        g_cases = [r for r in case_results if r["group"] == g]
        g_pass = sum(1 for r in g_cases if r["passed"])
        g_tot = len(g_cases)
        group_stats[g] = {
            "passed": g_pass,
            "total": g_tot,
            "pass_rate_pct": round((g_pass / g_tot) * 100.0, 1) if g_tot else 0.0,
        }

    core_cases = [r for r in case_results if r["core_15"]]
    core_passed = sum(1 for r in core_cases if r["passed"])
    passed_total = sum(1 for r in case_results if r["passed"])
    total_cases = len(case_results)

    diagnostics = {
        "grounding_draft_failure_cases": len(grounding_fail_case_ids),
        "grounding_draft_failure_case_ids": sorted(grounding_fail_case_ids),
        "grounding_draft_failures_total": grounding_fail_total,
        "loop_cap_reached_count": loop_cap_total,
        "llm_call_count": len(llm_call_durations),
        "llm_call_p50_ms": compute_percentile(llm_call_durations, 50),
        "llm_call_p95_ms": compute_percentile(llm_call_durations, 95),
        "llm_calls_per_turn_min": min(llm_calls_per_turn_nonzero) if llm_calls_per_turn_nonzero else 0,
        "llm_calls_per_turn_median": compute_percentile([float(x) for x in llm_calls_per_turn_nonzero], 50) if llm_calls_per_turn_nonzero else 0.0,
        "llm_calls_per_turn_max": max(llm_calls_per_turn_nonzero) if llm_calls_per_turn_nonzero else 0,
        "all_turns_llm_calls_min": min(llm_calls_per_turn_all) if llm_calls_per_turn_all else 0,
        "all_turns_llm_calls_median": compute_percentile([float(x) for x in llm_calls_per_turn_all], 50) if llm_calls_per_turn_all else 0.0,
        "all_turns_llm_calls_max": max(llm_calls_per_turn_all) if llm_calls_per_turn_all else 0,
    }

    summary = {
        "label": label,
        "model": GEMINI_MODEL,
        "retrieval_mode": mode,
        "enable_grounding": enable_grounding,
        "total_cases": total_cases,
        "passed_cases": passed_total,
        "overall_pass_rate_pct": round((passed_total / total_cases) * 100.0, 1) if total_cases else 0.0,
        "core_15_passed": core_passed,
        "core_15_total": len(core_cases),
        "core_15_pass_rate_pct": round((core_passed / len(core_cases)) * 100.0, 1) if core_cases else 0.0,
        "total_turns": total_turns_all,
        "p50_turn_latency_ms": compute_percentile(turn_latencies, 50),
        "p95_turn_latency_ms": compute_percentile(turn_latencies, 95),
        "avg_tokens_per_case": round(total_tokens_all / total_cases, 1) if total_cases else 0.0,
        "total_tokens": total_tokens_all,
        "avg_cost_usd_per_case": round(total_cost_all / total_cases, 6) if total_cases else 0.0,
        "total_cost_usd": round(total_cost_all, 6),
        "diagnostics": diagnostics,
        "groups": group_stats,
        "cases": case_results,
    }
    return summary


def print_summary(summary: Dict[str, Any]) -> None:
    print(f"\n## Summary: {summary['label']}")
    print(f"- **Model:** `{summary['model']}` | **Mode:** `{summary['retrieval_mode']}` | **Grounding:** `{summary['enable_grounding']}`")
    print("")
    print("| Group | Passed | Total | Pass Rate |")
    print("| :--- | :---: | :---: | :---: |")
    for g in REQUIRED_GROUPS:
        gs = summary["groups"][g]
        print(f"| `{g}` | {gs['passed']} | {gs['total']} | **{gs['pass_rate_pct']:.1f}%** |")
    print(f"| **Overall** | **{summary['passed_cases']}** | **{summary['total_cases']}** | **{summary['overall_pass_rate_pct']:.1f}%** |")
    if summary["total_cases"] > summary["core_15_total"]:
        print(f"| *Core-15 Subset* | *{summary['core_15_passed']}* | *{summary['core_15_total']}* | ***{summary['core_15_pass_rate_pct']:.1f}%*** |")
    print("")
    print(
        f"- **Latency (per turn):** p50 = `{summary['p50_turn_latency_ms']:.1f} ms` | p95 = `{summary['p95_turn_latency_ms']:.1f} ms` ({summary['total_turns']} turns)\n"
        f"- **Tokens:** avg/case = `{summary['avg_tokens_per_case']:.1f}` | total = `{summary['total_tokens']}`\n"
        f"- **Estimated Cost (USD):** avg/case = `${summary['avg_cost_usd_per_case']:.6f}` | total = `${summary['total_cost_usd']:.6f}`"
    )
    diag = summary.get("diagnostics")
    if diag:
        print(
            f"- **Diagnostics:** `grounding_check` draft failures = `{diag['grounding_draft_failure_cases']}` case(s) "
            f"({diag['grounding_draft_failures_total']} event(s), ids={diag['grounding_draft_failure_case_ids']}) | "
            f"`loop_cap_reached` = `{diag['loop_cap_reached_count']}` | "
            f"single `llm_call` p50/p95 = `{diag['llm_call_p50_ms']:.1f} / {diag['llm_call_p95_ms']:.1f} ms` ({diag['llm_call_count']} calls) | "
            f"`llm_call`/LLM-turn min/med/max = `{diag['llm_calls_per_turn_min']} / {diag['llm_calls_per_turn_median']:.1f} / {diag['llm_calls_per_turn_max']}`"
        )

    failing = [c for c in summary["cases"] if not c["passed"]]
    print(f"\n### Failing Cases ({len(failing)})")
    if not failing:
        print("None! All cases passed.")
        return
    for c in failing:
        print(f"\n- **{c['id']}** (`{c['group']}`, core_15={c['core_15']}) — {c['latency_ms']:.0f}ms, steps={c['steps_used']}, tokens={c['total_tokens']}")
        for f in c["failures"]:
            print(f"  - FAIL: {f}")
        snippet = (c["reply_snippet"] or "").replace("\n", " ")
        print(f"  - Reply snippet: `{snippet}`")


def print_ablation_table(setup_a: Dict[str, Any], setup_b: Dict[str, Any]) -> None:
    print("\n## Ablation Comparison: Setup A (BM25 + Grounding OFF) vs Setup B (Hybrid RRF + Grounding ON)")
    print("| Group | Setup A (BM25, No Grounding) | Setup B (Hybrid RRF + Grounding) | Delta |")
    print("| :--- | :---: | :---: | :---: |")
    for g in REQUIRED_GROUPS:
        a = setup_a["groups"][g]["pass_rate_pct"]
        b = setup_b["groups"][g]["pass_rate_pct"]
        print(f"| `{g}` | {setup_a['groups'][g]['passed']}/{setup_a['groups'][g]['total']} ({a:.1f}%) | {setup_b['groups'][g]['passed']}/{setup_b['groups'][g]['total']} ({b:.1f}%) | {b - a:+.1f} pp |")
    ao = setup_a["overall_pass_rate_pct"]
    bo = setup_b["overall_pass_rate_pct"]
    print(f"| **Overall** | **{setup_a['passed_cases']}/{setup_a['total_cases']} ({ao:.1f}%)** | **{setup_b['passed_cases']}/{setup_b['total_cases']} ({bo:.1f}%)** | **{bo - ao:+.1f} pp** |")
    print(f"| p50 / p95 Latency (ms) | {setup_a['p50_turn_latency_ms']:.0f} / {setup_a['p95_turn_latency_ms']:.0f} | {setup_b['p50_turn_latency_ms']:.0f} / {setup_b['p95_turn_latency_ms']:.0f} | — |")
    print(f"| Avg Tokens / Total Cost | {setup_a['avg_tokens_per_case']:.0f} / ${setup_a['total_cost_usd']:.5f} | {setup_b['avg_tokens_per_case']:.0f} / ${setup_b['total_cost_usd']:.5f} | — |")


def main() -> int:
    parser = argparse.ArgumentParser(description="OpsLedger End-to-End Evaluation Runner")
    parser.add_argument("--suite", choices=["15", "35"], default="15", help="Run core 15 Must-Have cases or all 35 Stretch cases.")
    parser.add_argument("--mode", choices=["hybrid", "bm25"], default="hybrid", help="Retrieval mode.")
    parser.add_argument("--grounding", action=argparse.BooleanOptionalAction, default=True, help="Enable deterministic grounding check.")
    parser.add_argument("--ablation", action="store_true", help="Run Setup A (bm25, grounding=False) vs Setup B (hybrid, grounding=True).")
    parser.add_argument("--delay", type=float, default=1.2, help="Seconds to pause between cases to protect RPM limits.")
    parser.add_argument("--output", type=str, default="evals/results_latest.json", help="Output JSON report path.")
    parser.add_argument("--save-setup-b", type=str, default=None, help="Optional standalone JSON path for Setup B during --ablation.")
    args = parser.parse_args()

    all_cases = load_dataset(DATASET_PATH)
    selected_cases = filter_dataset(all_cases, args.suite)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.ablation:
        setup_a = run_setup("Setup A (BM25 + Grounding OFF)", selected_cases, mode="bm25", enable_grounding=False, delay_s=args.delay)
        setup_b = run_setup("Setup B (Hybrid RRF + Grounding ON)", selected_cases, mode="hybrid", enable_grounding=True, delay_s=args.delay)
        print_summary(setup_a)
        print_summary(setup_b)
        print_ablation_table(setup_a, setup_b)
        payload = {"ablation": True, "suite": args.suite, "setup_a": setup_a, "setup_b": setup_b}
        if args.save_setup_b:
            b_path = Path(args.save_setup_b)
            b_path.parent.mkdir(parents=True, exist_ok=True)
            b_path.write_text(json.dumps({"ablation": False, "suite": args.suite, **setup_b}, indent=2), encoding="utf-8")
            print(f"Saved standalone Setup B report to: {b_path}")
    else:
        label = f"Suite {args.suite} ({args.mode}, grounding={args.grounding})"
        summary = run_setup(label, selected_cases, mode=args.mode, enable_grounding=args.grounding, delay_s=args.delay)
        print_summary(summary)
        payload = {"ablation": False, "suite": args.suite, **summary}

    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved full JSON report to: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
