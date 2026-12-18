"""Knowledge Graph linking modules, error codes, versions, components, and KB documents."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import networkx as nx

from solution.config import ERROR_PREFIX_TO_MODULE
from solution.knowledge_base import KBDocument
from solution.normalize import extract_error_codes, extract_versions, normalize_hinglish_and_typos

DOMAIN_CONCEPTS: dict[str, tuple[str, ...]] = {
    "month_close": ("month close", "closed month", "reopen", "trial balance"),
    "cash_book": ("cash book", "cancelled payment", "voided payment", "show cancelled"),
    "petty_cash": ("petty cash", "voucher", "wide voucher"),
    "bank_import": ("bank upload", "bank file", "first data row", "booking date", "value date", "bank matching"),
    "supplier_bill": ("supplier bill", "abandoned draft", "bill date", "older dates"),
    "payment_match": ("matched", "unpaid bill", "foreign money", "0.01", "rounding"),
    "stock_valuation": ("stock value", "value run", "valuation", "waiting", "another run"),
    "stock_reservation": ("reserved", "reservation", "cancelled order", "free stock", "on the shelf"),
    "inventory_count": ("count screen", "count page", "count unit", "carton", "box size", "pieces"),
    "serial_import": ("serial", "starting zeroes", "leading zero"),
    "use_by_expiry": ("use-by", "expired", "expiry", "disposal"),
    "quality_hold": ("quality hold", "inspection passed", "release to stock"),
    "stock_transfer": ("transfer", "moved yesterday", "receiving store"),
    "tool_loan": ("tool loan", "overdue", "lending period", "hand-back"),
    "credit_limit": ("credit check", "credit limit", "credit controller", "owes"),
    "e_invoice": ("government invoice", "government number", "einv", "token service", "portal password"),
    "sales_print": ("document language", "show discount", "print choices", "headings print"),
    "price_list": ("price list", "rate", "start and end date"),
    "packing_message": ("warehouse message", "customer message", "picking copy", "delivery contact"),
    "sales_return": ("returned goods", "credit draft", "allocation enquiry"),
    "po_approval": ("approval history", "approver", "convert released requisition", "replacement buyer"),
    "goods_receipt": ("goods receipt", "extra goods", "accepted quantity", "surplus", "abandoned receipt"),
    "supplier_master": ("supplier record", "order email", "departed", "old street", "old supplier address"),
    "supplier_catalogue": ("supplier catalogue", "item mapping", "part code", "part number", "product number"),
    "payslip": ("payslip", "pay slip", "employee page", "choose the right year", "company logo"),
    "payroll_run": ("pay plan", "first month", "bank preview", "pay date", "day for payment", "cut-off"),
    "attendance_leave": ("attendance", "refresh approved leave", "clock records", "days counted", "time sheet", "absent"),
    "employee_transfer": ("department", "move starts", "directory"),
    "document_access": ("access group", "audit history", "permission", "grey", "disabled"),
    "pdf_rendering": ("pdf", "blank", "empty pdf", "loses lines", "stops at"),
    "duplicate_save": ("two drafts", "two order numbers", "one press", "one click", "slow save"),
}

EXCLUSION_CLAUSE_RE = re.compile(
    r"\b(?:no|without|neither)\s+(?:holds?|transfers?|attendance|pay\s+run|drafts?|errors?)\b(?:\s+(?:or|nor|yet)\s+\w+){0,5}",
    re.I,
)


def _strip_ruled_out_clauses(text: str) -> str:
    """Remove explicitly ruled-out conditions like 'No holds or transfers' before concept matching."""
    return EXCLUSION_CLAUSE_RE.sub(" ", text)


def extract_concepts(text: str) -> list[str]:
    cleaned = _strip_ruled_out_clauses(text)
    norm = normalize_hinglish_and_typos(cleaned).lower()
    found: list[str] = []
    for concept, phrases in DOMAIN_CONCEPTS.items():
        if any(p in norm for p in phrases):
            found.append(concept)
    return found


def build_knowledge_graph(docs: list[KBDocument]) -> nx.Graph:
    """Build heterogeneous KB graph connecting docs, modules, error codes, versions, components, concepts."""
    graph = nx.Graph()

    for doc in docs:
        doc_node = f"doc:{doc.doc_id}"
        graph.add_node(
            doc_node,
            kind="doc",
            doc_id=doc.doc_id,
            source_id=doc.source_id,
            source_type=doc.source_type,
            module=doc.module,
        )

        mod_node = f"module:{doc.module}"
        graph.add_node(mod_node, kind="module", label=doc.module)
        graph.add_edge(doc_node, mod_node, rel="BELONGS_TO", weight=0.4)

        for code in doc.error_codes:
            err_node = f"err:{code.upper()}"
            graph.add_node(err_node, kind="error_code", label=code.upper())
            graph.add_edge(doc_node, err_node, rel="HAS_ERROR", weight=1.0)
            prefix = code.split("-", 1)[0].upper()
            if prefix in ERROR_PREFIX_TO_MODULE:
                graph.add_edge(err_node, f"module:{ERROR_PREFIX_TO_MODULE[prefix]}", rel="PREFIX_OF", weight=0.6)

        for ver in doc.versions:
            ver_node = f"ver:{ver}"
            graph.add_node(ver_node, kind="version", label=ver)
            graph.add_edge(doc_node, ver_node, rel="MENTIONS_VERSION", weight=0.5)

        for comp in doc.components:
            comp_node = f"comp:{comp}"
            graph.add_node(comp_node, kind="component", label=comp)
            graph.add_edge(doc_node, comp_node, rel="AFFECTS", weight=0.7)

        for concept in extract_concepts(f"{doc.title} {doc.search_text}"):
            con_node = f"concept:{concept}"
            graph.add_node(con_node, kind="concept", label=concept)
            graph.add_edge(doc_node, con_node, rel="HAS_CONCEPT", weight=0.8)

    return graph


def save_graph(graph: nx.Graph, path: Path) -> None:
    data = nx.node_link_data(graph, edges="links")
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def load_graph(path: Path) -> nx.Graph:
    data = json.loads(path.read_text(encoding="utf-8"))
    return nx.node_link_graph(data, edges="links")


def score_graph_matches(
    graph: nx.Graph,
    query_text: str,
    predicted_module: str | None = None,
) -> tuple[dict[str, float], list[str]]:
    """Score KB documents using 1-hop and 2-hop graph entity traversal from query anchors."""
    codes = extract_error_codes(query_text)
    versions = extract_versions(query_text)
    concepts = extract_concepts(query_text)

    doc_scores: dict[str, float] = {}
    matched_paths: list[str] = []

    def _add(doc_node: str, delta: float, path_desc: str) -> None:
        doc_id = graph.nodes[doc_node]["doc_id"]
        doc_scores[doc_id] = doc_scores.get(doc_id, 0.0) + delta
        if len(matched_paths) < 12:
            matched_paths.append(path_desc)

    # Strong anchors: exact error codes
    for code in codes:
        err_node = f"err:{code.upper()}"
        if err_node in graph:
            for nbr in graph.neighbors(err_node):
                if graph.nodes[nbr].get("kind") == "doc":
                    _add(nbr, 0.55, f"{err_node} -> {nbr}")
                    # 2-hop via shared module or concept from matched error ticket
                    for hop2 in graph.neighbors(nbr):
                        if graph.nodes[hop2].get("kind") == "concept":
                            for doc2 in graph.neighbors(hop2):
                                if doc2 != nbr and graph.nodes[doc2].get("kind") == "doc":
                                    _add(doc2, 0.12, f"{err_node} -> {nbr} -> {hop2} -> {doc2}")

    # Concept anchors: link query symptoms to matching tickets and module notes
    for concept in concepts:
        con_node = f"concept:{concept}"
        if con_node in graph:
            for nbr in graph.neighbors(con_node):
                if graph.nodes[nbr].get("kind") == "doc":
                    weight = 0.32 if graph.nodes[nbr].get("source_type") == "module_note" else 0.28
                    _add(nbr, weight, f"{con_node} -> {nbr}")

    # Version anchors (e.g., 9.2.6 regression issues)
    for ver in versions:
        ver_node = f"ver:{ver}"
        if ver_node in graph:
            for nbr in graph.neighbors(ver_node):
                if graph.nodes[nbr].get("kind") == "doc":
                    if not predicted_module or graph.nodes[nbr].get("module") == predicted_module:
                        _add(nbr, 0.18, f"{ver_node} -> {nbr}")

    # Mild module consistency boost when query anchors already matched
    if predicted_module and predicted_module != "other":
        for doc_id in list(doc_scores):
            doc_node = f"doc:{doc_id}"
            if graph.nodes[doc_node].get("module") == predicted_module:
                doc_scores[doc_id] += 0.08

    # Normalize into [0, 1]
    if doc_scores:
        max_val = max(doc_scores.values())
        if max_val > 1.0:
            doc_scores = {k: round(v / max_val, 4) for k, v in doc_scores.items()}

    return doc_scores, matched_paths
