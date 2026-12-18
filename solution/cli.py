"""Command-line interface supporting index, predict, evaluate, and view."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from solution.config import Settings
from solution.metrics import compute_metrics
from solution.pipeline import SupportAssistantPipeline, build_and_save_index
from solution.security import render_ticket_view


def cmd_index(args: argparse.Namespace, settings: Settings) -> int:
    tickets_path = Path(args.tickets)
    if not tickets_path.is_file():
        print(f"Error: tickets file not found: {tickets_path}", file=sys.stderr)
        return 1

    modules_dir = Path(args.modules) if args.modules else settings.modules_dir
    index_dir = Path(args.index_dir) if args.index_dir else settings.index_dir
    meta = build_and_save_index(tickets_path, modules_dir, index_dir, settings)
    print(json.dumps({"status": "indexed", "index_dir": str(index_dir), **meta}, indent=2))
    return 0


def cmd_predict(args: argparse.Namespace, settings: Settings) -> int:
    input_path = Path(args.input)
    output_path = Path(args.output)
    if not input_path.is_file():
        print(f"Error: input JSONL file not found: {input_path}", file=sys.stderr)
        return 1

    index_dir = Path(args.index_dir) if args.index_dir else settings.index_dir
    pipeline = SupportAssistantPipeline.from_index_or_build(settings, index_dir=index_dir)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = input_path.read_text(encoding="utf-8").splitlines()
    count = 0
    with output_path.open("w", encoding="utf-8") as fout:
        for idx, line in enumerate(lines, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                raw = json.loads(stripped)
            except json.JSONDecodeError:
                raw = {"ticket_id": f"INVALID-LINE-{idx}", "subject": "", "description": stripped}
            pred = pipeline.analyze_ticket(raw)
            fout.write(json.dumps(pred, ensure_ascii=False) + "\n")
            count += 1

    print(f"Wrote {count} predictions to {output_path}")
    return 0


def cmd_evaluate(args: argparse.Namespace, settings: Settings) -> int:
    gold_path = Path(args.gold)
    out_path = Path(args.out)
    if not gold_path.is_file():
        print(f"Error: gold JSON file not found: {gold_path}", file=sys.stderr)
        return 1

    index_dir = Path(args.index_dir) if args.index_dir else settings.index_dir
    pipeline = SupportAssistantPipeline.from_index_or_build(settings, index_dir=index_dir)

    gold_items = json.loads(gold_path.read_text(encoding="utf-8"))
    predictions = [pipeline.analyze_ticket(item["input"]) for item in gold_items]

    if args.predictions_out:
        p_out = Path(args.predictions_out)
        p_out.parent.mkdir(parents=True, exist_ok=True)
        with p_out.open("w", encoding="utf-8") as fout:
            for pred in predictions:
                fout.write(json.dumps(pred, ensure_ascii=False) + "\n")

    candidate_name = args.candidate_name or settings.candidate_name
    result = compute_metrics(
        predictions=predictions,
        gold_items=gold_items,
        candidate_name=candidate_name,
        dataset_name=gold_path.name,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


def cmd_view(args: argparse.Namespace) -> int:
    preds_path = Path(args.predictions)
    if not preds_path.is_file():
        print(f"Error: predictions file not found: {preds_path}", file=sys.stderr)
        return 1

    target = None
    for line in preds_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        if obj.get("ticket_id") == args.ticket_id:
            target = obj
            break

    if target is None:
        print(f"Error: ticket_id '{args.ticket_id}' not found in {preds_path}", file=sys.stderr)
        return 1

    try:
        viewed = render_ticket_view(
            prediction=target,
            role=args.role,
            user=args.user,
            assigned_to=args.assigned_to,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(viewed, indent=2, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m solution", description="AI Support Ticket Assistant")
    sub = parser.add_subparsers(dest="command", required=True)

    p_idx = sub.add_parser("index", help="Build search index and Knowledge Graph from past tickets")
    p_idx.add_argument("--tickets", required=True, help="Path to past_tickets.json")
    p_idx.add_argument("--modules", default=None, help="Optional path to modules directory")
    p_idx.add_argument("--index-dir", default=None, help="Optional directory to store index artifacts")

    p_pred = sub.add_parser("predict", help="Predict structured resolutions for JSONL tickets")
    p_pred.add_argument("--input", required=True, help="Path to input JSONL file")
    p_pred.add_argument("--output", required=True, help="Path to output JSONL file")
    p_pred.add_argument("--index-dir", default=None, help="Optional index directory")

    p_eval = sub.add_parser("evaluate", help="Evaluate predictions against gold dataset and emit metrics.json")
    p_eval.add_argument("--gold", required=True, help="Path to gold evaluation JSON file")
    p_eval.add_argument("--out", required=True, help="Path to output metrics.json")
    p_eval.add_argument("--predictions-out", default=None, help="Optional JSONL path for saving predictions")
    p_eval.add_argument("--candidate-name", default=None, help="Optional candidate name override")
    p_eval.add_argument("--index-dir", default=None, help="Optional index directory")

    p_view = sub.add_parser("view", help="Render role-restricted view of a single ticket prediction")
    p_view.add_argument("--predictions", required=True, help="Path to predictions JSONL")
    p_view.add_argument("--ticket-id", required=True, help="Ticket ID to display")
    p_view.add_argument("--role", required=True, choices=["client", "support", "functional", "developer"])
    p_view.add_argument("--user", default=None, help="Viewer user ID (required for developer assignment check)")
    p_view.add_argument("--assigned-to", default=None, help="Assigned developer user ID")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    settings = Settings.from_env()

    if args.command == "index":
        return cmd_index(args, settings)
    if args.command == "predict":
        return cmd_predict(args, settings)
    if args.command == "evaluate":
        return cmd_evaluate(args, settings)
    if args.command == "view":
        return cmd_view(args)
    return 1
