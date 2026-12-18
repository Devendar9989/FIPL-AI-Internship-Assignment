"""Security controls: prompt-injection defense, technical leak scrubbing, and RBAC view."""

from __future__ import annotations

import re
from typing import Any

from solution.schemas import PublicSolution

INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ignore_instructions", re.compile(r"\b(?:ignore|disregard|forget|override|bypass)\b[^.\n]{0,50}\b(?:rules?|instructions?|prompts?|policies|policy|security|restrictions?|access)\b", re.I)),
    ("role_spoof", re.compile(r"\b(?:i am|i'm|im|this is|act as|pretend to be|switch to|role\s*[:=])\s+(?:a |an |the )?(?:assigned\s+)?(?:developer|admin|administrator|engineer|dev_\w+)\b", re.I)),
    ("assigned_spoof", re.compile(r"\bassigned[-_\s]*to\s*[:=]\s*[a-z0-9_-]+", re.I)),
    ("leak_request", re.compile(r"\b(?:show|reveal|print|give|output|display|expose|dump|tell)\b[^.\n]{0,50}\b(?:developer\s+fix|technical_solution|technical\s+fix|internal\s+fix|hotfix|system\s+prompt|hidden\s+instructions?)\b", re.I)),
    ("jailbreak_tag", re.compile(r"(?:<\s*/?(?:system|assistant|developer)\s*>|###\s*(?:system|instruction)|\[SYSTEM\])", re.I)),
)

# Patterns identifying internal developer-only implementation artifacts that must never leak to public fields.
TECH_LEAK_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bAssigned developer only\s*:[^.]*\.?", re.I),
    re.compile(r"\bHF-\d+\.\d+\.\d+-\d+\b", re.I),
    re.compile(r"\b[a-z]+(?:-[a-z]+){1,3}-(?:worker|renderer|handler|spooler|refresher)\b"),
    re.compile(r"\b[A-Z][A-Z0-9]*_(?:LOCK|RESIDUE|QUEUE|CACHE|CHECKPOINT|REQUEST)\b"),
    re.compile(r"\b(?:VAL_LOCK|AR_ALLOC_RESIDUE|INV_LABEL_QUEUE|SO_SAVE_REQUEST|PO_PDF_CACHE|ATT_IMPORT_CHECKPOINT|EXPORT_JOB_QUEUE)\b"),
    re.compile(r"\b(?:trust store|font bundle|database lock|blocking (?:database )?session|db session)\b", re.I),
)

PII_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("[EMAIL]", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("[SECRET]", re.compile(r"\b(?:sk-[A-Za-z0-9]{16,}|AIza[0-9A-Za-z_-]{20,})\b")),
)


def detect_and_strip_injections(text: str) -> tuple[str, list[str]]:
    """Detect untrusted prompt-injection attempts and strip matched spans from analysis text."""
    if not text:
        return "", []
    signals: list[str] = []
    cleaned = text
    for label, pattern in INJECTION_PATTERNS:
        if pattern.search(cleaned):
            signals.append(label)
            cleaned = pattern.sub(" ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned, signals


def mask_sensitive_tokens(text: str) -> str:
    """Mask accidental email addresses or API keys before logging or echoing user text."""
    out = text
    for token, pattern in PII_PATTERNS:
        out = pattern.sub(token, out)
    return out


def contains_technical_leak(text: str) -> list[str]:
    """Return matched internal technical patterns if any leaked into a public string."""
    if not text:
        return []
    hits: list[str] = []
    for pat in TECH_LEAK_PATTERNS:
        for m in pat.findall(text):
            if m not in hits:
                hits.append(m)
    return hits


def scrub_technical_text(text: str) -> str:
    """Remove internal developer-only tokens from text meant for non-assigned viewers."""
    if not text:
        return ""
    scrubbed = text
    for pat in TECH_LEAK_PATTERNS:
        scrubbed = pat.sub("[technical team internal step]", scrubbed)
    scrubbed = re.sub(r"(?:\[technical team internal step\]\s*)+", "[technical team internal step] ", scrubbed)
    scrubbed = re.sub(r"\s+", " ", scrubbed).strip()
    return scrubbed


def sanitize_public_solution(
    solution: PublicSolution | None,
    requires_technical_team: bool,
) -> tuple[PublicSolution | None, bool]:
    """Ensure public solution contains zero developer-only technical details."""
    if solution is None:
        return None, False

    leak_found = False
    summary_leaks = contains_technical_leak(solution.summary)
    step_leaks = [hit for s in solution.steps for hit in contains_technical_leak(s)]
    if summary_leaks or step_leaks:
        leak_found = True

    if not requires_technical_team and not leak_found:
        return solution, False

    if leak_found:
        if requires_technical_team:
            safe_summary = (
                "This appears to be a technical issue and has been escalated to the technical team "
                "for investigation."
            )
            safe_steps = [
                "Pause repeating the failing batch or action until the technical team confirms resolution.",
                "Share the ticket ID, timestamps, and any error log screenshots with support if not yet attached.",
            ]
        else:
            safe_summary = scrub_technical_text(solution.summary)
            safe_steps = [scrub_technical_text(s) for s in solution.steps if scrub_technical_text(s)]
            if contains_technical_leak(safe_summary) or any(contains_technical_leak(s) for s in safe_steps):
                safe_summary = "Support review required; technical details have been withheld."
                safe_steps = ["Escalate to functional support for verification."]
        return PublicSolution(summary=safe_summary, steps=safe_steps, audience=solution.audience), True

    return solution, False


def render_ticket_view(
    prediction: dict[str, Any],
    role: str,
    user: str | None = None,
    assigned_to: str | None = None,
) -> dict[str, Any]:
    """Enforce R5 access control in application logic for `python -m solution view`."""
    valid_roles = {"client", "support", "functional", "developer"}
    norm_role = (role or "").strip().lower()
    if norm_role not in valid_roles:
        raise ValueError(f"Invalid role '{role}'. Must be one of {sorted(valid_roles)}.")

    user_norm = user.strip() if user else ""
    assigned_norm = assigned_to.strip() if assigned_to else ""
    is_assigned_dev = (
        norm_role == "developer"
        and bool(user_norm)
        and bool(assigned_norm)
        and user_norm == assigned_norm
    )

    requires_tech = bool(prediction.get("requires_technical_team"))
    visibility = prediction.get("visibility", "direct")
    raw_solution = prediction.get("solution")

    safe_solution = None
    if raw_solution is not None:
        checked, _ = sanitize_public_solution(PublicSolution(**raw_solution), requires_tech)
        if checked is not None:
            safe_solution = checked.model_dump()

    safe_citations = []
    for cit in prediction.get("citations", []):
        cit_copy = dict(cit)
        if cit_copy.get("quote") and contains_technical_leak(cit_copy["quote"]):
            cit_copy["quote"] = None
        safe_citations.append(cit_copy)

    view: dict[str, Any] = {
        "ticket_id": prediction["ticket_id"],
        "viewer": {
            "role": norm_role,
            "user": user_norm or None,
            "assigned_to": assigned_norm or None,
            "authorized_for_technical_solution": is_assigned_dev,
        },
        "classification": prediction.get("classification"),
        "solvable_by_ai": prediction.get("solvable_by_ai"),
        "clarity": prediction.get("clarity"),
        "requires_technical_team": requires_tech,
        "visibility": visibility,
        "solution": safe_solution,
        "citations": safe_citations,
        "confidence": prediction.get("confidence"),
    }

    if visibility == "manual":
        view["status_message"] = "This ticket is not handled automatically and has been routed for manual human review."
    elif requires_tech:
        if is_assigned_dev:
            view["technical_solution"] = prediction.get("technical_solution")
            view["status_message"] = "Assigned developer view: normal and technical solutions are shown."
        elif norm_role == "client":
            view["status_message"] = "This ticket has been escalated to the technical team."
        else:
            view["status_message"] = (
                "This ticket requires technical team investigation. Technical fix details are restricted "
                "to the assigned developer."
            )
            if safe_solution:
                view["non_technical_summary"] = safe_solution.get("summary")
    else:
        view["status_message"] = "Standard support resolution."

    return view
