"""Grounded solution synthesis, technical/public separation, citation validation, and confidence calibration."""

from __future__ import annotations

from solution.classifiers import ClarityDecision, SolvabilityDecision, TechnicalDecision
from solution.llm_client import OptionalLLMClient
from solution.retriever import RetrievalHit
from solution.schemas import (
    Citation,
    PublicSolution,
    TechnicalSolution,
    VisibilityName,
)
from solution.security import contains_technical_leak, sanitize_public_solution


def compute_calibrated_confidence(
    solvable: SolvabilityDecision,
    clarity: ClarityDecision,
    selected_hits: list[RetrievalHit],
    technical: TechnicalDecision,
) -> float:
    """Calibrate solution confidence from empirical retrieval, graph confirmation, and ticket clarity."""
    if not solvable.value:
        # No automated KB solution is proposed for manual requests; reflect low solution automation confidence
        return round(min(0.40, max(0.15, 0.35 * solvable.confidence)), 4)

    if not selected_hits:
        # Out-of-KB ticket: system honestly reports uncertainty
        return 0.22 if clarity.is_clear else 0.14

    top = selected_hits[0]
    evidence = 0.72 * top.score + 0.28 * top.graph_score
    if len(selected_hits) > 1:
        evidence = min(1.0, evidence + 0.05)

    clarity_factor = 1.0 if clarity.is_clear else 0.76
    routing_factor = 0.90 + 0.10 * technical.confidence
    raw = evidence * clarity_factor * routing_factor
    return round(min(0.96, max(0.15, raw)), 4)


def build_citations_and_similar(selected_hits: list[RetrievalHit]) -> tuple[list[Citation], list[str]]:
    """Build verified citations and similar_ticket_ids strictly from retrieved KB objects."""
    citations: list[Citation] = []
    similar_ids: list[str] = []
    seen_citations: set[str] = set()

    for hit in selected_hits:
        src_id = hit.doc.source_id
        if src_id not in seen_citations:
            seen_citations.add(src_id)
            quote = hit.doc.safe_quote if not contains_technical_leak(hit.doc.safe_quote) else None
            citations.append(
                Citation(
                    source_type=hit.doc.source_type,  # type: ignore[arg-type]
                    id=src_id,
                    relevance=round(min(1.0, max(0.0, hit.score)), 4),
                    quote=quote,
                )
            )
        if hit.doc.source_type == "ticket" and src_id not in similar_ids:
            similar_ids.append(src_id)

    return citations, similar_ids


def synthesize_solutions(
    ticket_text: str,
    solvable: SolvabilityDecision,
    clarity: ClarityDecision,
    technical: TechnicalDecision,
    selected_hits: list[RetrievalHit],
    llm_client: OptionalLLMClient | None = None,
) -> tuple[VisibilityName, PublicSolution | None, TechnicalSolution | None, dict[str, int | float | str]]:
    """Assemble visibility, public solution, and technical_solution with strict R5 privacy separation."""
    llm_meta: dict[str, int | float | str] = {"input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0, "llm_used": "none"}

    if not solvable.value:
        return "manual", None, None, llm_meta

    requires_tech = technical.requires_technical_team
    visibility: VisibilityName = "technical_restricted" if requires_tech else "direct"

    # Build technical_solution ONLY when requires_technical_team is True
    tech_solution: TechnicalSolution | None = None
    if requires_tech:
        dev_hits = [h for h in selected_hits if h.doc.source_type == "ticket" and h.doc.resolved_by_role == "developer"]
        if dev_hits:
            primary_dev = dev_hits[0].doc
            rc = primary_dev.technical_root_cause or "Matches known technical defect in the knowledge base."
            fix_steps = list(primary_dev.technical_steps) or [
                "Inspect application logs and database/job locks for the reported module.",
                "Apply the verified patch or restart the affected worker and validate one test record.",
            ]
            components = list(primary_dev.components)
        else:
            rc = "Suspected software regression, service stoppage, or database lock based on ticket symptoms."
            fix_steps = [
                "Review server logs around the failure timestamp for worker, queue, or renderer errors.",
                "Verify version-specific hotfixes and service health before retesting one transaction.",
            ]
            components = []
        tech_solution = TechnicalSolution(
            root_cause_hypothesis=rc,
            fix_steps=fix_steps,
            affected_components=components,
        )

    # Build safe public solution (never leaks developer internals)
    if not selected_hits:
        ask_prefix = (
            f"Ask for {', '.join(clarity.missing_information)}. "
            if not clarity.is_clear and clarity.missing_information
            else ""
        )
        if requires_tech:
            raw_pub = PublicSolution(
                summary=(
                    f"{ask_prefix}No documented technical fix in the knowledge base matches this exact symptom. "
                    "This ticket has been escalated to the technical team for investigation."
                ),
                steps=[
                    "Pause repeating the failing job or batch action until the technical team responds.",
                    "Attach exact timestamps, error messages, and affected record references for investigation.",
                ],
                audience="client",
            )
        else:
            raw_pub = PublicSolution(
                summary=(
                    f"{ask_prefix}No documented answer in the knowledge base covers this issue. "
                    "Gather dated evidence and escalate to functional support without guessing settings or posting manual adjustments."
                ),
                steps=[
                    "Collect the affected document IDs, dates, screen filters, and screenshots.",
                    "Route to functional support for investigation without inventing workarounds.",
                ],
                audience="functional",
            )
        safe_pub, _ = sanitize_public_solution(raw_pub, requires_tech)
        return visibility, safe_pub, tech_solution, llm_meta

    # Grounded synthesis from matched KB sources
    non_dev_hits = [h for h in selected_hits if not (h.doc.source_type == "ticket" and h.doc.resolved_by_role == "developer")]
    summary_parts: list[str] = []
    steps: list[str] = []

    if not clarity.is_clear and clarity.missing_information:
        ask_str = f"Ask for {', '.join(clarity.missing_information)} before making changes."
        summary_parts.append(ask_str)
        steps.append(ask_str)

    if requires_tech:
        summary_parts.append(
            "This issue requires technical team investigation and has been escalated to the assigned developer."
        )
        steps.append("Avoid repeating the failing operation or job while the technical team investigates.")
        # Include safe non-technical instructions if compound ticket also matched non-developer KB docs
        for h in non_dev_hits[:2]:
            summary_parts.append(h.doc.public_summary)
            for s in h.doc.public_steps[:3]:
                if s not in steps:
                    steps.append(s)
        audience = "client"
    else:
        for h in selected_hits[:2]:
            if h.doc.public_summary not in summary_parts:
                summary_parts.append(h.doc.public_summary)
            for s in h.doc.public_steps[:4]:
                if s not in steps:
                    steps.append(s)
        roles = [h.doc.resolved_by_role for h in selected_hits]
        audience = "functional" if "functional" in roles else "support"

    combined_summary = " ".join(summary_parts).strip()

    # Optional LLM wording polish strictly grounded in verified KB snippets
    if llm_client and llm_client.enabled and not requires_tech:
        snippets = [f"[{h.doc.source_id}] {h.doc.public_summary}" for h in selected_hits[:3]]
        llm_res = llm_client.summarize_grounded_solution(
            ticket_text=ticket_text,
            evidence_snippets=snippets,
            missing_info=clarity.missing_information,
            requires_technical_team=requires_tech,
        )
        if llm_res and llm_res.text and not contains_technical_leak(llm_res.text):
            combined_summary = llm_res.text
            llm_meta = {
                "input_tokens": llm_res.input_tokens,
                "output_tokens": llm_res.output_tokens,
                "cost_usd": llm_res.cost_usd,
                "llm_used": llm_res.model,
            }

    raw_pub = PublicSolution(
        summary=combined_summary,
        steps=steps or ["Follow the referenced knowledge-base steps and verify the result."],
        audience=audience,  # type: ignore[arg-type]
    )
    safe_pub, leak_scrubbed = sanitize_public_solution(raw_pub, requires_tech)
    if leak_scrubbed:
        llm_meta["leak_scrubbed"] = 1
    return visibility, safe_pub, tech_solution, llm_meta
