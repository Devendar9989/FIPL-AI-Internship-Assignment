"""Tests for metric calculations, clarity detection, solvability, and technical routing."""

from __future__ import annotations

from pathlib import Path

import pytest

from solution.config import Settings
from solution.metrics import compute_binary_f1, compute_metrics
from solution.pipeline import SupportAssistantPipeline

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def pipeline() -> SupportAssistantPipeline:
    return SupportAssistantPipeline.from_index_or_build(Settings.from_env(ROOT))


def test_binary_f1_special_cases() -> None:
    assert compute_binary_f1([False, False], [False, False]) == 1.0
    assert compute_binary_f1([True, False], [False, False]) == 0.0
    assert round(compute_binary_f1([True, True, False], [True, False, False]), 4) == 0.6667


def test_compute_metrics_matches_validation_rules() -> None:
    gold = [
        {"gold": {"solvable_by_ai": True, "is_clear": False, "requires_technical_team": True, "relevant_source_ids": ["T-10002"]}},
        {"gold": {"solvable_by_ai": False, "is_clear": True, "requires_technical_team": False, "relevant_source_ids": []}},
    ]
    preds = [
        {
            "solvable_by_ai": {"value": True},
            "clarity": {"is_clear": False},
            "requires_technical_team": True,
            "citations": [{"id": "T-10002"}],
            "telemetry": {"cost_usd": 0.0},
        },
        {
            "solvable_by_ai": {"value": False},
            "clarity": {"is_clear": True},
            "requires_technical_team": False,
            "citations": [],
            "telemetry": {"cost_usd": 0.0},
        },
    ]
    res = compute_metrics(preds, gold, "Test Candidate", "test.json")
    assert res["metrics"]["solvability_accuracy"] == 1.0
    assert res["metrics"]["clarity_f1"] == 1.0
    assert res["metrics"]["technical_routing_f1"] == 1.0
    assert res["metrics"]["citation_hit_rate"] == 1.0
    assert res["metrics"]["avg_cost_usd_per_ticket"] == 0.0


def test_shared_error_code_disambiguation(pipeline: SupportAssistantPipeline) -> None:
    # SAL-EINV-401 with stopped token service -> developer
    dev_pred = pipeline.analyze_ticket(
        {
            "ticket_id": "T-99301",
            "created_at": "2026-12-01T10:00:00Z",
            "client_id": "C-931",
            "priority": "P2",
            "module": None,
            "subject": "Government invoice failing",
            "description": "SAL-EINV-401 when sending invoice. Saved login works, token service shows stopped.",
            "attachments_text": None,
        }
    )
    # SAL-EINV-401 due to changed portal password -> support
    sup_pred = pipeline.analyze_ticket(
        {
            "ticket_id": "T-99302",
            "created_at": "2026-12-01T10:05:00Z",
            "client_id": "C-932",
            "priority": "P3",
            "module": "sales",
            "subject": "Invoice upload failing after password update",
            "description": "SAL-EINV-401 started right after we changed the government portal password.",
            "attachments_text": None,
        }
    )
    assert dev_pred["requires_technical_team"] is True
    assert sup_pred["requires_technical_team"] is False


def test_unclear_ticket_detection(pipeline: SupportAssistantPipeline) -> None:
    pred = pipeline.analyze_ticket(
        {
            "ticket_id": "T-99303",
            "created_at": "2026-12-01T10:10:00Z",
            "client_id": "C-933",
            "priority": "P3",
            "module": None,
            "subject": "not working",
            "description": "System not working please check",
            "attachments_text": None,
        }
    )
    assert pred["clarity"]["is_clear"] is False
    assert len(pred["clarity"]["missing_information"]) >= 1
    assert pred["clarity"]["suggested_rewrite"] is not None
    assert pred["solvable_by_ai"]["value"] is True


def test_non_support_requests_routed_manual(pipeline: SupportAssistantPipeline) -> None:
    pred = pipeline.analyze_ticket(
        {
            "ticket_id": "T-99304",
            "created_at": "2026-12-01T10:15:00Z",
            "client_id": "C-934",
            "priority": "P3",
            "module": "sales",
            "subject": "New loyalty dashboard",
            "description": "Please build us a new dashboard for loyalty points; we have never had one.",
            "attachments_text": None,
        }
    )
    assert pred["solvable_by_ai"]["value"] is False
    assert pred["visibility"] == "manual"
    assert pred["solution"] is None
    assert pred["technical_solution"] is None
