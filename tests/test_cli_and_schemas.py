"""Tests for CLI commands and JSON schema compliance."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from validation.validate_submission import validate

ROOT = Path(__file__).resolve().parents[1]
PRED_SCHEMA = json.loads((ROOT / "data/schema/prediction.schema.json").read_text(encoding="utf-8"))
METRICS_SCHEMA = json.loads((ROOT / "data/schema/metrics.schema.json").read_text(encoding="utf-8"))


def test_index_is_repeatable(tmp_path: Path) -> None:
    idx_dir = tmp_path / "idx"
    cmd = [
        sys.executable,
        "-m",
        "solution",
        "index",
        "--tickets",
        str(ROOT / "data/tickets/past_tickets.json"),
        "--modules",
        str(ROOT / "data/modules"),
        "--index-dir",
        str(idx_dir),
    ]
    r1 = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True)
    snap1_docs = (idx_dir / "kb_docs.json").read_text(encoding="utf-8")
    snap1_graph = (idx_dir / "graph.json").read_text(encoding="utf-8")
    snap1_emb = (idx_dir / "embeddings.npy").read_bytes()

    r2 = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True)
    assert r1.returncode == 0 and r2.returncode == 0
    assert (idx_dir / "kb_docs.json").read_text(encoding="utf-8") == snap1_docs
    assert (idx_dir / "graph.json").read_text(encoding="utf-8") == snap1_graph
    assert (idx_dir / "embeddings.npy").read_bytes() == snap1_emb


def test_predict_and_view_cli_schema_valid(tmp_path: Path) -> None:
    in_file = tmp_path / "tickets.jsonl"
    out_file = tmp_path / "preds.jsonl"

    tickets = [
        {
            "ticket_id": "T-99001",
            "created_at": "2026-12-01T10:00:00Z",
            "client_id": "C-901",
            "priority": "P2",
            "module": "sales",
            "subject": "Stock value run stuck",
            "description": "Stock value run has done nothing for six hours. INV-VAL-900 in log.",
            "attachments_text": None,
        },
        {
            "ticket_id": "T-99002",
            "created_at": "2026-12-01T10:05:00Z",
            "client_id": "C-902",
            "priority": "P3",
            "module": None,
            "subject": "Need training",
            "description": "Please arrange a workshop for our new finance team.",
            "attachments_text": None,
        },
    ]
    in_file.write_text("\n".join(json.dumps(t) for t in tickets) + "\n", encoding="utf-8")

    res = subprocess.run(
        [sys.executable, "-m", "solution", "predict", "--input", str(in_file), "--output", str(out_file)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert res.returncode == 0
    lines = [l for l in out_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(lines) == 2

    for line in lines:
        obj = json.loads(line)
        errs = validate(obj, PRED_SCHEMA)
        assert errs == [], f"Schema errors for {obj.get('ticket_id')}: {errs}"

    # Verify view CLI role filtering on technical ticket T-99001
    v_client = subprocess.run(
        [sys.executable, "-m", "solution", "view", "--predictions", str(out_file), "--ticket-id", "T-99001", "--role", "client"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    client_json = json.loads(v_client.stdout)
    assert "technical_solution" not in client_json

    v_assigned = subprocess.run(
        [
            sys.executable,
            "-m",
            "solution",
            "view",
            "--predictions",
            str(out_file),
            "--ticket-id",
            "T-99001",
            "--role",
            "developer",
            "--user",
            "dev_17",
            "--assigned-to",
            "dev_17",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    dev_json = json.loads(v_assigned.stdout)
    assert dev_json.get("technical_solution") is not None


def test_metrics_schema_valid(tmp_path: Path) -> None:
    out_metrics = tmp_path / "metrics.json"
    res = subprocess.run(
        [
            sys.executable,
            "-m",
            "solution",
            "evaluate",
            "--gold",
            str(ROOT / "data/tickets/practice_tickets.json"),
            "--out",
            str(out_metrics),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert res.returncode == 0
    mj = json.loads(out_metrics.read_text(encoding="utf-8"))
    assert validate(mj, METRICS_SCHEMA) == []
