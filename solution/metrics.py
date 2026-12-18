"""Exact evaluation metrics matching validation/VALIDATION.md."""

from __future__ import annotations

from typing import Any


def compute_binary_f1(y_true: list[bool], y_pred: list[bool]) -> float:
    """Compute F1 with exact special-case handling specified in VALIDATION.md."""
    tp = sum(1 for t, p in zip(y_true, y_pred) if t and p)
    fp = sum(1 for t, p in zip(y_true, y_pred) if not t and p)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t and not p)

    if tp + fp == 0 and tp + fn == 0:
        return 1.0
    if tp == 0:
        return 0.0
    return (2.0 * tp) / (2.0 * tp + fp + fn)


def compute_metrics(
    predictions: list[dict[str, Any]],
    gold_items: list[dict[str, Any]],
    candidate_name: str,
    dataset_name: str,
) -> dict[str, Any]:
    """Compute the 5 required metrics rounded to 4 decimals in metrics.schema.json format."""
    if len(predictions) != len(gold_items):
        raise ValueError(f"Prediction count ({len(predictions)}) != gold count ({len(gold_items)}).")
    if not gold_items:
        raise ValueError("Gold dataset cannot be empty.")

    n = len(gold_items)
    solv_correct = sum(
        1
        for pred, item in zip(predictions, gold_items)
        if bool(pred["solvable_by_ai"]["value"]) == bool(item["gold"]["solvable_by_ai"])
    )
    solv_acc = round(solv_correct / n, 4)

    # clarity_f1 positive class = unclear ticket (is_clear is False)
    clarity_true = [not bool(item["gold"]["is_clear"]) for item in gold_items]
    clarity_pred = [not bool(pred["clarity"]["is_clear"]) for pred in predictions]
    clarity_f1 = round(compute_binary_f1(clarity_true, clarity_pred), 4)

    # technical_routing_f1 positive class = requires_technical_team is True
    tech_true = [bool(item["gold"]["requires_technical_team"]) for item in gold_items]
    tech_pred = [bool(pred["requires_technical_team"]) for pred in predictions]
    tech_f1 = round(compute_binary_f1(tech_true, tech_pred), 4)

    # citation_hit_rate over tickets with non-empty gold relevant_source_ids
    with_sources = [
        (pred, item)
        for pred, item in zip(predictions, gold_items)
        if item["gold"].get("relevant_source_ids")
    ]
    if not with_sources:
        cit_hit_rate = 0.0
    else:
        hits = 0
        for pred, item in with_sources:
            gold_ids = set(item["gold"]["relevant_source_ids"])
            pred_ids = {c["id"] for c in pred.get("citations", [])}
            if gold_ids & pred_ids:
                hits += 1
        cit_hit_rate = round(hits / len(with_sources), 4)

    avg_cost = round(sum(float(p["telemetry"]["cost_usd"]) for p in predictions) / n, 4)

    return {
        "schema_version": "1.0",
        "candidate_name": candidate_name,
        "dataset": dataset_name,
        "n_tickets": n,
        "metrics": {
            "solvability_accuracy": solv_acc,
            "clarity_f1": clarity_f1,
            "technical_routing_f1": tech_f1,
            "citation_hit_rate": cit_hit_rate,
            "avg_cost_usd_per_ticket": avg_cost,
        },
    }
