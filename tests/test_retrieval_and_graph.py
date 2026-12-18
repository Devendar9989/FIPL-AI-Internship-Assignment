"""Tests for hybrid retrieval, Knowledge Graph links, Hinglish handling, and citation safety."""

from __future__ import annotations

from pathlib import Path

import pytest

from solution.config import Settings
from solution.pipeline import SupportAssistantPipeline

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def pipeline() -> SupportAssistantPipeline:
    return SupportAssistantPipeline.from_index_or_build(Settings.from_env(ROOT))


def test_citations_only_reference_real_kb_ids(pipeline: SupportAssistantPipeline) -> None:
    valid_ids = {d.source_id for d in pipeline.docs}
    pred = pipeline.analyze_ticket(
        {
            "ticket_id": "T-99201",
            "created_at": "2026-12-01T09:00:00Z",
            "client_id": "C-921",
            "priority": "P3",
            "module": "sales",  # intentionally wrong portal dropdown
            "subject": "Supplier bill error",
            "description": "Old month bill will not post with FIN-AP-217.",
            "attachments_text": None,
        }
    )
    assert pred["classification"]["module"] == "finance"
    assert len(pred["citations"]) >= 1
    assert all(c["id"] in valid_ids for c in pred["citations"])
    assert "T-10001" in [c["id"] for c in pred["citations"]]


def test_hinglish_ticket_retrieves_correct_module_and_source(pipeline: SupportAssistantPipeline) -> None:
    pred = pipeline.analyze_ticket(
        {
            "ticket_id": "T-99202",
            "created_at": "2026-12-01T09:10:00Z",
            "client_id": "C-922",
            "priority": "P2",
            "module": None,
            "subject": "Stock value job atka hua hai",
            "description": "Bhai stock value run 6 ghante se atka hua hai, INV-VAL-900 aa raha hai log mein.",
            "attachments_text": None,
        }
    )
    assert pred["classification"]["module"] == "inventory"
    assert pred["requires_technical_team"] is True
    assert any(c["id"] in {"T-10002", "T-10015"} for c in pred["citations"])


def test_compound_ticket_retrieves_multiple_sources(pipeline: SupportAssistantPipeline) -> None:
    pred = pipeline.analyze_ticket(
        {
            "ticket_id": "T-99203",
            "created_at": "2026-12-01T09:15:00Z",
            "client_id": "C-923",
            "priority": "P2",
            "module": "finance",
            "subject": "Blank PDF and petty cash voucher cut off",
            "description": "Cash book downloads blank after update with FIN-PRINT-620. Also petty cash voucher preview cuts off the reason.",
            "attachments_text": None,
        }
    )
    cited_ids = {c["id"] for c in pred["citations"]}
    assert "T-10032" in cited_ids
    assert "MOD-FINANCE" in cited_ids


def test_unseen_error_code_refuses_hallucinated_citations(pipeline: SupportAssistantPipeline) -> None:
    pred = pipeline.analyze_ticket(
        {
            "ticket_id": "T-99204",
            "created_at": "2026-12-01T09:20:00Z",
            "client_id": "C-924",
            "priority": "P3",
            "module": "finance",
            "subject": "Unknown tax rounding error",
            "description": "FIN-TAX-999 appears when generating quarterly tax summary reconciliation XML.",
            "attachments_text": None,
        }
    )
    assert pred["solvable_by_ai"]["value"] is True
    assert pred["citations"] == []
    assert pred["confidence"] <= 0.35
    assert "no documented answer" in pred["solution"]["summary"].lower()
