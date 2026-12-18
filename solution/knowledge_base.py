"""Knowledge base ingestion, module inference, and safe public/technical splitting."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from solution.config import ERROR_PREFIX_TO_MODULE, MODULE_NOTE_IDS, VALID_MODULES
from solution.normalize import (
    TECH_IDENT_RE,
    extract_error_codes,
    extract_versions,
    normalize_hinglish_and_typos,
)
from solution.security import contains_technical_leak, scrub_technical_text

NON_SUPPORT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:new dashboard|new screen|new feature|build a new|create a new report|custom report)\b", re.I),
    re.compile(r"\b(?:training|workshop|arrange a session|new people need help)\b", re.I),
    re.compile(r"\b(?:vpn|scanner|printer hardware|keyboard layout|wifi|laptop|mouse)\b", re.I),
    re.compile(r"\b(?:licence|license|renewal price|quotation|quote for|what will .* cost)\b", re.I),
    re.compile(r"\b(?:data migration|bring .* years of records|new connection|have no connection yet)\b", re.I),
)

MODULE_ANCHOR_KEYWORDS: dict[str, tuple[str, ...]] = {
    "finance": (
        "supplier bill", "unpaid bill", "cash book", "petty cash", "voucher", "month close", "closed month",
        "trial balance", "bank upload", "bank matching", "payment", "receipt", "expense claim",
        "account total", "reconcile", "foreign money", "ledger", "credit controller", "statement",
        "voided payment", "cancelled payment", "bill",
    ),
    "inventory": (
        "stock", "store", "stores", "shelf", "goods receipt", "goods issue", "stock value", "valuation",
        "reservation", "reserved", "tool loan", "use-by", "expired", "batch", "quality hold",
        "serial", "count sheet", "count screen", "count page", "count unit", "carton", "crate",
        "pallet label", "shelf label", "transfer", "picking", "delivery store",
    ),
    "sales": (
        "customer", "customer bill", "customer's bill", "sales order", "credit check", "credit limit",
        "government invoice", "einv", "price list", "rate", "discount", "quote copy", "quoted prices",
        "unsigned paper quotes", "picking copy", "customer copy", "delivery note", "delivery address",
        "document language", "return", "credit draft", "salesperson", "coupon", "birthday coupon",
        "birthday offers",
    ),
    "procurement": (
        "purchase order", "buyer", "supplier", "quote request", "declined quote", "purchasing",
        "approver", "approval history", "accepted quantity", "extra goods", "surplus", "send away",
        "sent away", "catalogue", "catalog", "requisition", "reminder", "order email", "po",
    ),
    "hr_payroll": (
        "employee", "hr", "payroll", "pay plan", "payslip", "pay slip", "salary", "wage",
        "joining date", "bank file", "bank preview", "pay date", "day for payment", "pay run",
        "emergency contact", "badge", "attendance", "time sheet", "timesheet", "absent",
        "leave", "department", "clock record", "staff document", "contract",
    ),
}

MODULE_ANCHOR_PATTERNS: dict[str, tuple[tuple[re.Pattern[str], int], ...]] = {
    mod: tuple(
        (re.compile(rf"\b{re.escape(kw)}s?\b", re.I), 2 if " " in kw else 1)
        for kw in keywords
    )
    for mod, keywords in MODULE_ANCHOR_KEYWORDS.items()
}


@dataclass
class KBDocument:
    """Single searchable chunk or ticket stored in the local index."""

    doc_id: str
    source_id: str
    source_type: str  # "ticket" or "module_note"
    module: str
    is_support_problem: bool
    was_initially_unclear: bool
    resolved_by_role: str
    error_codes: list[str]
    versions: list[str]
    components: list[str]
    title: str
    symptom_text: str
    search_text: str
    public_summary: str
    public_steps: list[str]
    technical_root_cause: str | None
    technical_steps: list[str]
    safe_quote: str
    missing_hints: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "KBDocument":
        return cls(**data)


def infer_module_from_content(text: str, error_codes: list[str], fallback_module: str | None = None) -> str:
    """Infer true ERP module from error prefixes and domain terminology without trusting noisy tags."""
    for code in error_codes:
        prefix = code.split("-", 1)[0].upper()
        if prefix in ERROR_PREFIX_TO_MODULE:
            mapped = ERROR_PREFIX_TO_MODULE[prefix]
            if mapped != "other":
                return mapped

    lowered = normalize_hinglish_and_typos(text).lower()
    scores: dict[str, int] = {m: 0 for m in MODULE_ANCHOR_PATTERNS}
    for mod, patterns in MODULE_ANCHOR_PATTERNS.items():
        for pat, weight in patterns:
            if pat.search(lowered):
                scores[mod] += weight

    best_mod = max(scores, key=lambda k: scores[k])
    if scores[best_mod] > 0:
        return best_mod
    if fallback_module in VALID_MODULES:
        return fallback_module
    return "other"


def _is_non_support_text(text: str) -> bool:
    return any(p.search(text) for p in NON_SUPPORT_PATTERNS)


def _split_ticket_solution(ticket: dict[str, Any]) -> tuple[str, list[str], str | None, list[str], list[str]]:
    """Separate public-safe summary/steps from developer-only fix steps in past tickets."""
    role = ticket.get("resolved_by_role", "support")
    raw_sol = str(ticket.get("solution") or "").strip()
    raw_steps = [str(s).strip() for s in ticket.get("resolution_steps") or [] if str(s).strip()]
    root_cause = str(ticket.get("root_cause") or "").strip()
    components = sorted(set(TECH_IDENT_RE.findall(f"{raw_sol} {' '.join(raw_steps)}")))

    if role != "developer":
        # Strip leading "after asking," framing cleanly while keeping actionable steps
        pub_summary = re.sub(r"^after asking,\s*", "", raw_sol, flags=re.I).strip()
        if pub_summary:
            pub_summary = pub_summary[0].upper() + pub_summary[1:]
        return pub_summary, raw_steps, None, [], components

    # Developer ticket: isolate safe public message from "Assigned developer only: ..." instructions
    sentences = re.split(r"(?<=[.!?])\s+", raw_sol)
    safe_sentences: list[str] = []
    for sent in sentences:
        if re.search(r"\bAssigned developer only\b", sent, re.I):
            continue
        if contains_technical_leak(sent):
            continue
        safe_sentences.append(sent)

    if not safe_sentences:
        safe_summary = (
            "This matches a known technical issue requiring developer intervention. "
            "It has been escalated to the technical team."
        )
    else:
        safe_summary = scrub_technical_text(" ".join(safe_sentences))
        if "technical team" not in safe_summary.lower():
            safe_summary = safe_summary.rstrip(".") + ". Escalated to the technical team."

    safe_steps = [
        "Escalate to the technical team and avoid repeating the failing job or action until confirmed resolved."
    ]
    tech_steps = list(raw_steps)
    # Also parse detailed steps after "Assigned developer only:" if richer than resolution_steps
    m = re.search(r"Assigned developer only\s*:\s*([^.]+(?:\.[^.]+)?)", raw_sol, re.I)
    if m:
        detailed = m.group(1).strip().rstrip(".")
        if detailed and detailed not in tech_steps:
            tech_steps.insert(0, detailed)

    return safe_summary, safe_steps, root_cause or None, tech_steps, components


def _extract_missing_hints(raw_steps: list[str], was_unclear: bool) -> list[str]:
    """Extract parameters that support had to ask for in historical unclear tickets."""
    if not was_unclear:
        return []
    hints: list[str] = []
    for step in raw_steps:
        if step.lower().startswith("ask "):
            cleaned = re.sub(r"^ask\s+(?:for|which|whether)\s+", "", step, flags=re.I).strip(" .")
            if cleaned:
                hints.append(cleaned)
    return hints


def load_past_ticket_docs(tickets_path: Path) -> list[KBDocument]:
    """Load historical tickets as structured KBDocument objects."""
    raw_list = json.loads(tickets_path.read_text(encoding="utf-8"))
    docs: list[KBDocument] = []
    for item in sorted(raw_list, key=lambda x: x["ticket_id"]):
        tid = item["ticket_id"]
        subj = str(item.get("subject") or "").strip()
        desc = str(item.get("description") or "").strip()
        att = str(item.get("attachments_text") or "").strip()
        root_cause = str(item.get("root_cause") or "").strip()
        sol = str(item.get("solution") or "").strip()
        raw_steps = [str(s).strip() for s in item.get("resolution_steps") or []]
        err_codes = [str(c).upper() for c in (item.get("error_codes") or [])]
        if not err_codes:
            err_codes = extract_error_codes(f"{subj} {desc} {att}")
        versions = extract_versions(f"{subj} {desc} {sol}")
        role = str(item.get("resolved_by_role") or "support")

        was_unclear = sol.lower().startswith("after asking")
        full_context = " ".join(p for p in [subj, desc, att, root_cause, sol] if p)
        inferred_mod = infer_module_from_content(full_context, err_codes, item.get("module"))
        is_support = not _is_non_support_text(full_context)

        pub_summary, pub_steps, tech_rc, tech_steps, components = _split_ticket_solution(item)
        symptom_text = " . ".join(p for p in [subj, desc, att] if p)
        # Keep search text focused on symptom + root cause + public steps (avoid raw dev tokens dominating symptom retrieval)
        search_text = " . ".join(p for p in [subj, desc, att, root_cause, pub_summary] if p)
        safe_quote_src = f"{subj}: {desc}" if not contains_technical_leak(desc) else subj
        safe_quote = safe_quote_src[:240]

        docs.append(
            KBDocument(
                doc_id=tid,
                source_id=tid,
                source_type="ticket",
                module=inferred_mod,
                is_support_problem=is_support,
                was_initially_unclear=was_unclear,
                resolved_by_role=role,
                error_codes=err_codes,
                versions=versions,
                components=components,
                title=subj,
                symptom_text=symptom_text,
                search_text=search_text,
                public_summary=pub_summary,
                public_steps=pub_steps,
                technical_root_cause=tech_rc,
                technical_steps=tech_steps,
                safe_quote=safe_quote,
                missing_hints=_extract_missing_hints(raw_steps, was_unclear),
            )
        )
    return docs


def load_module_note_docs(modules_dir: Path) -> list[KBDocument]:
    """Chunk module note files into granular paragraph/bullet documents citing MOD-<MODULE>."""
    docs: list[KBDocument] = []
    if not modules_dir.is_dir():
        return docs

    for file_path in sorted(modules_dir.glob("*.txt")):
        module_name = file_path.stem.lower()
        if module_name not in MODULE_NOTE_IDS:
            continue
        source_id = MODULE_NOTE_IDS[module_name]
        lines = [line.strip() for line in file_path.read_text(encoding="utf-8").splitlines()]
        non_empty = [line for line in lines if line]

        # Extract bullet items individually for crisp retrieval, plus non-bullet flow paragraphs
        flow_lines: list[str] = []
        bullet_idx = 0
        flow_idx = 0
        for line in non_empty[1:]:  # skip informal file header line
            if line.startswith("- "):
                bullet_text = line[2:].strip()
                bullet_idx += 1
                title, _, fix = bullet_text.partition(":")
                steps = [s.strip() for s in re.split(r"[;.]", fix) if s.strip()] if fix else [bullet_text]
                docs.append(
                    KBDocument(
                        doc_id=f"{source_id}#bullet-{bullet_idx}",
                        source_id=source_id,
                        source_type="module_note",
                        module=module_name,
                        is_support_problem=True,
                        was_initially_unclear=False,
                        resolved_by_role="functional" if "functional" in bullet_text.lower() or "hr" in bullet_text.lower() else "support",
                        error_codes=extract_error_codes(bullet_text),
                        versions=[],
                        components=[],
                        title=title.strip(),
                        symptom_text=title.strip(),
                        search_text=bullet_text,
                        public_summary=bullet_text,
                        public_steps=steps,
                        technical_root_cause=None,
                        technical_steps=[],
                        safe_quote=bullet_text[:280],
                        missing_hints=[],
                    )
                )
            elif not line.endswith(":"):
                flow_lines.append(line)
                # Group single operational paragraphs into discrete chunks
                flow_idx += 1
                docs.append(
                    KBDocument(
                        doc_id=f"{source_id}#flow-{flow_idx}",
                        source_id=source_id,
                        source_type="module_note",
                        module=module_name,
                        is_support_problem=True,
                        was_initially_unclear=False,
                        resolved_by_role="functional" if "functional" in line.lower() or "controller" in line.lower() else "support",
                        error_codes=extract_error_codes(line),
                        versions=[],
                        components=[],
                        title=f"{module_name} workflow note",
                        symptom_text=line,
                        search_text=line,
                        public_summary=line,
                        public_steps=[s.strip() for s in line.split(".") if s.strip()],
                        technical_root_cause=None,
                        technical_steps=[],
                        safe_quote=line[:280],
                        missing_hints=[],
                    )
                )

    return docs


def load_all_kb_documents(tickets_path: Path, modules_dir: Path) -> list[KBDocument]:
    """Load and combine past tickets and module note chunks deterministically."""
    return load_past_ticket_docs(tickets_path) + load_module_note_docs(modules_dir)
