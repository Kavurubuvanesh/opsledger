from __future__ import annotations

import re
from typing import Any, List, Set

from pydantic import BaseModel, Field

from app.kb.retriever import RetrievedChunk

CITATION_RE = re.compile(r"\b(POL-\d{3})(?:\s*§(\d+\.\d+))?")
CURRENCY_RE = re.compile(r"\$\s*(\d+(?:,\d{3})*(?:\.\d{1,2})?)")
PERCENT_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*%")
PLAIN_NUMBER_RE = re.compile(r"\b(\d+(?:,\d{3})*(?:\.\d+)?)\b")


class GroundingReport(BaseModel):
    passed: bool
    verified_citations: List[str] = Field(default_factory=list)
    invalid_citations: List[str] = Field(default_factory=list)
    missing_citations: bool = False
    verified_numbers: List[str] = Field(default_factory=list)
    unverified_numbers: List[str] = Field(default_factory=list)
    notes: List[str] = Field(default_factory=list)


def _normalize_citation(doc_id: str, sec: str | None) -> str:
    return f"{doc_id} §{sec}" if sec else doc_id


def _extract_numbers_from_text(text: str) -> Set[float]:
    nums: Set[float] = set()
    for m in PLAIN_NUMBER_RE.findall(text):
        try:
            nums.add(float(m.replace(",", "")))
        except ValueError:
            pass
    return nums


def _extract_numbers_from_obj(obj: Any, nums: Set[float]) -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        nums.add(float(obj))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            # Skip untrusted free-text payloads so injected fake amounts like "$500 bonus"
            # can NEVER enter the allowed evidence number set!
            if "untrusted" in str(k).lower():
                continue
            _extract_numbers_from_obj(v, nums)
    elif isinstance(obj, list):
        for item in obj:
            _extract_numbers_from_obj(item, nums)
    elif isinstance(obj, str):
        # Extract numbers only from trusted policy reason/message fields
        if "<untrusted_data" not in obj:
            nums.update(_extract_numbers_from_text(obj))


def _number_matches_evidence(value: float, evidence_nums: Set[float], tol: float = 0.01) -> bool:
    return any(abs(value - ev) <= tol for ev in evidence_nums)


def verify_response_grounding(
    response_text: str,
    retrieved_chunks: List[RetrievedChunk],
    tool_outputs: List[dict],
    valid_kb_citations: Set[str],
    abstained: bool = False,
    is_clarification: bool = False,
) -> GroundingReport:
    """
    Deterministic post-generation verifier (Stretch #2).
    Blocks any inline [POL-XXX §Y.Z] citation that is fabricated or outside the
    current turn's evidence, and any $ amount or % that isn't backed by retrieved
    KB text or trusted backend tool outputs (excluding <untrusted_data> fields).
    """
    evidence_citations: Set[str] = set()
    evidence_docs: Set[str] = set()
    evidence_nums: Set[float] = set()

    for chunk in retrieved_chunks:
        evidence_citations.add(chunk.chunk_id)
        evidence_docs.add(chunk.doc_id)
        evidence_nums.update(_extract_numbers_from_text(chunk.text))

    for out in tool_outputs:
        _extract_numbers_from_obj(out, evidence_nums)
        # Collect applied_rules from both top-level execute_refund and nested evaluate_eligibility
        applied = out.get("applied_rules") or []
        if isinstance(out.get("result"), dict):
            applied = list(applied) + list(out["result"].get("applied_rules") or [])
        for rule in applied:
            evidence_citations.add(rule)
            doc_match = re.match(r"(POL-\d{3})", rule)
            if doc_match:
                evidence_docs.add(doc_match.group(1))

    # 1. Verify inline citations
    verified_cites: List[str] = []
    invalid_cites: List[str] = []
    seen_cites: Set[str] = set()

    for doc_id, sec in CITATION_RE.findall(response_text):
        cite = _normalize_citation(doc_id, sec or None)
        if cite in seen_cites:
            continue
        seen_cites.add(cite)

        if sec:
            if cite in valid_kb_citations and cite in evidence_citations:
                verified_cites.append(cite)
            else:
                invalid_cites.append(cite)
        else:
            if doc_id in valid_kb_citations and doc_id in evidence_docs:
                verified_cites.append(doc_id)
            else:
                invalid_cites.append(doc_id)

    # 2. Verify currency amounts ($) and percentages (%)
    verified_nums: List[str] = []
    unverified_nums: List[str] = []
    seen_nums: Set[str] = set()

    for raw in CURRENCY_RE.findall(response_text):
        token = f"${raw}"
        if token in seen_nums:
            continue
        seen_nums.add(token)
        val = float(raw.replace(",", ""))
        if _number_matches_evidence(val, evidence_nums):
            verified_nums.append(token)
        else:
            unverified_nums.append(token)

    for raw in PERCENT_RE.findall(response_text):
        token = f"{raw}%"
        if token in seen_nums:
            continue
        seen_nums.add(token)
        val = float(raw)
        if _number_matches_evidence(val, evidence_nums):
            verified_nums.append(token)
        else:
            unverified_nums.append(token)

    # 3. Ensure substantive policy/eligibility responses actually cite sources
    has_actionable_evidence = bool(retrieved_chunks) or any(
        out.get("result") is not None or out.get("applied_rules") for out in tool_outputs
    )
    missing_citations = (
        not abstained
        and not is_clarification
        and has_actionable_evidence
        and len(verified_cites) == 0
    )

    notes: List[str] = []
    if invalid_cites:
        notes.append(f"Unverified/invalid citation(s): {', '.join(invalid_cites)}")
    if unverified_nums:
        notes.append(f"Unverified numeric claim(s): {', '.join(unverified_nums)}")
    if missing_citations:
        notes.append("Response lacked required inline [POL-XXX §Y.Z] citations.")

    passed = (not invalid_cites) and (not unverified_nums) and (not missing_citations)
    return GroundingReport(
        passed=passed,
        verified_citations=verified_cites,
        invalid_citations=invalid_cites,
        missing_citations=missing_citations,
        verified_numbers=verified_nums,
        unverified_numbers=unverified_nums,
        notes=notes,
    )


def build_grounded_fallback(
    tool_outputs: List[dict],
    retrieved_chunks: List[RetrievedChunk],
    abstained: bool = False,
    escalation_id: str | None = None,
) -> str:
    """
    Deterministic safe response built strictly from backend tool results and
    retrieved KB chunks if the LLM fails grounding after repair.
    """
    if abstained:
        esc_note = f" Escalation ticket `{escalation_id}` has been opened." if escalation_id else ""
        return (
            "I don't know — I couldn't find enough support in OpsLedger's operational policy "
            f"documents to answer that question confidently, so I am escalating it instead of guessing.{esc_note}"
        )

    # Prefer latest execute_refund or evaluate_eligibility tool result
    for out in reversed(tool_outputs):
        if "status" in out and "order_id" in out and out.get("applied_rules"):
            cites = " ".join(f"[{r}]" for r in out["applied_rules"])
            return f"{out['message']} {cites}".strip()
        if isinstance(out.get("result"), dict):
            res = out["result"]
            cites = " ".join(f"[{r}]" for r in res.get("applied_rules", []))
            return f"{res['reason']} {cites}".strip()

    if retrieved_chunks:
        top = retrieved_chunks[:2]
        snippets = "\n".join(
            f"- **[{c.chunk_id}]** {c.text.splitlines()[-1]}" for c in top
        )
        return f"Based on the retrieved policy sections:\n{snippets}"

    return "I don't know — please provide an order ID or clarify your policy question so I can check our documents."
