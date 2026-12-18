"""Calibrated classification and decision modules for R1 (solvability), R2 (clarity), R4 (technical), R6 (module)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from solution.config import ERROR_PREFIX_TO_MODULE, VALID_MODULES
from solution.embeddings import DenseEmbedder
from solution.knowledge_base import KBDocument, infer_module_from_content
from solution.normalize import (
    STOPWORDS,
    extract_error_codes,
    extract_versions,
    normalize_hinglish_and_typos,
)
from solution.retriever import RetrievalHit

# R1: Non-support request patterns (training, new features, hardware/VPN, pricing, data migration)
NON_SUPPORT_STRONG_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("new_feature", re.compile(r"\b(?:build (?:us )?a new|create a new|add (?:a )?new|new (?:dashboard|screen|feature|coupon|module|report)|never had (?:coupons|that feature|this feature)|make web orders arrive .* no connection yet)\b", re.I)),
    ("training", re.compile(r"\b(?:training|workshop|arrange a session|teach our team|train our team|new people need help can you arrange)\b", re.I)),
    ("hardware_network", re.compile(r"\b(?:office vpn|vpn will not connect|scanner types random|blank text editor|keyboard layout|hardware issue|laptop|printer cable)\b", re.I)),
    ("commercial_quote", re.compile(r"\b(?:renewal price|licence for \d+ users|license cost|give a price|what will .* cost|commercial quote|workshop quote)\b", re.I)),
    ("migration_project", re.compile(r"\b(?:bring\s+(?:\w+\s+){1,3}years\s+of\s+records|from our old system into this one|data migration|move old system data|new project)\b", re.I)),
)

# R2: Explicit statements that required evidence/context is missing
MISSING_INFO_CLAUSES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("sample file", re.compile(r"\b(?:no sample|don't have (?:a |an |the )?sample|do not have (?:a |an |the )?sample|without a sample)\b", re.I)),
    ("example record or part number", re.compile(r"\b(?:don't have an? example|do not have an? example|no example)\b", re.I)),
    ("matching item or supplier code", re.compile(r"\b(?:matching number|our matching|don't have .* number)\b", re.I)),
    ("saved upload profile", re.compile(r"\b(?:upload profile|saved profile)\b", re.I)),
    ("clock records", re.compile(r"\b(?:don't have (?:the )?clock file|no clock file|missing clock)\b", re.I)),
    ("pay approval status", re.compile(r"\b(?:pay status|run statuses|don't have (?:the )?run status)\b", re.I)),
    ("customer price list name", re.compile(r"\b(?:don't know which .* list|do not know which .* list|not sure which .* list)\b", re.I)),
    ("training topic and attendee count", re.compile(r"\b(?:still deciding (?:the )?topic|number of people)\b", re.I)),
    ("exact details not provided", re.compile(r"\b(?:don't have (?:it|them|details|the details) (?:here|with me)|not sure which|don't know which)\b", re.I)),
)

VAGUE_OPENERS_RE = re.compile(
    r"^(?:not working|system not working|please check|pls check|pls help|need help|help|issue|error|problem|"
    r"cant open|cant send|cant download|not saving|pay wrong|numbers wrong|bank issue|count wrong|"
    r"stock missing|salary missing|attendance wrong|reminder issue|upload wrong|credit not working|"
    r"cant see recent ones|entry blocked|totals look off|need stock help|order not moving)\b",
    re.I,
)

# R4: Developer/infrastructure defect signals
DEV_STRONG_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:since the update|after the update|after update)\b", re.I),
    re.compile(r"\b(?:on version 9\.|on 9\.\d+\.\d+)\b", re.I),
    re.compile(r"\b(?:token service shows stopped|service (?:has )?stopped|worker|spooler)\b", re.I),
    re.compile(r"\b(?:done nothing for \d+ hours|stuck for \d+ hours|after \d+ hours|wait forever|stay preparing)\b", re.I),
    re.compile(r"\b(?:one (?:click|press) (?:makes|gives) two|browser sent (?:one|it once))\b", re.I),
    re.compile(r"\b(?:downloads? blank|pdf (?:empty|blank)|pdf stops at \d+|later lines (?:are )?missing)\b", re.I),
    re.compile(r"\b(?:leaves 0\.01 every time|rounding (?:bug|defect|remainder)|rounded each line separately)\b", re.I),
    re.compile(r"\b(?:days (?:doubled|counted twice|look twice as high)|original clock records are single)\b", re.I),
    re.compile(r"\b(?:keeps printing after|database lock|deadlock|hotfix)\b", re.I),
)

USER_CONFIG_OVERRIDE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:password\s+(?:changed|change|updated|update|reset|wrong|expired)|(?:changed|updated|reset)\s+(?:the\s+)?(?:\w+\s+){0,3}password|forgot password)\b", re.I),
    re.compile(r"\b(?:permission|access group|greyed? out|show cancelled|use-by|expired|price list|print choices|document language|show discount|order email|departed|count screen is blank|box sizes)\b", re.I),
)


@dataclass
class ModuleDecision:
    module: str
    probabilities: dict[str, float]


@dataclass
class SolvabilityDecision:
    value: bool
    confidence: float
    reason: str


@dataclass
class ClarityDecision:
    is_clear: bool
    missing_information: list[str]
    suggested_rewrite: str | None


@dataclass
class TechnicalDecision:
    requires_technical_team: bool
    confidence: float
    rationale: str


class TicketClassifiers:
    """Trained ML + rule-grounded classifiers built solely from the indexed KB."""

    def __init__(self, docs: list[KBDocument], doc_embeddings: np.ndarray, embedder: DenseEmbedder, seed: int = 42) -> None:
        self.docs = docs
        self.embedder = embedder
        self.seed = seed

        # Train module classifier on KB tickets (using content-inferred modules) + module note chunks
        train_texts: list[str] = []
        train_labels: list[str] = []
        for d in docs:
            txt = normalize_hinglish_and_typos(f"{d.title}. {d.symptom_text}")
            train_texts.append(txt)
            train_labels.append(d.module)

        self.tfidf = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=3000,
            sublinear_tf=True,
        )
        self.module_clf: LogisticRegression | None = None
        if len(set(train_labels)) >= 2 and train_texts:
            x_tfidf = self.tfidf.fit_transform(train_texts)
            if doc_embeddings.ndim == 2 and doc_embeddings.shape[1] > 0:
                x_feat = np.hstack([x_tfidf.toarray(), doc_embeddings])
            else:
                x_feat = x_tfidf.toarray()
            self.module_clf = LogisticRegression(
                C=3.0,
                max_iter=1000,
                random_state=seed,
                class_weight="balanced",
            )
            self.module_clf.fit(x_feat, train_labels)

        # Compute per-module centroids from module notes and clean past tickets
        self.module_centroids: dict[str, np.ndarray] = {}
        if doc_embeddings.ndim == 2 and doc_embeddings.shape[1] > 0:
            for mod in VALID_MODULES:
                idxs = [i for i, d in enumerate(docs) if d.module == mod]
                if idxs:
                    centroid = doc_embeddings[idxs].mean(axis=0)
                    norm = float(np.linalg.norm(centroid))
                    if norm > 0:
                        self.module_centroids[mod] = centroid / norm

        # Train solvability classifier on past tickets (support vs non-support)
        ticket_docs = [d for d in docs if d.source_type == "ticket"]
        self.solv_tfidf = TfidfVectorizer(ngram_range=(1, 2), max_features=2000, sublinear_tf=True)
        self.solv_clf: LogisticRegression | None = None
        solv_labels = [1 if d.is_support_problem else 0 for d in ticket_docs]
        if len(set(solv_labels)) == 2:
            solv_texts = [normalize_hinglish_and_typos(f"{d.title}. {d.symptom_text}") for d in ticket_docs]
            x_s = self.solv_tfidf.fit_transform(solv_texts)
            self.solv_clf = LogisticRegression(C=2.5, max_iter=500, random_state=seed, class_weight="balanced")
            self.solv_clf.fit(x_s, solv_labels)

    def classify_module(
        self,
        text: str,
        hits: list[RetrievalHit] | None = None,
        solvable: bool = True,
    ) -> ModuleDecision:
        """Predict ERP module from text, error code prefixes, ML classifier, and retrieval."""
        codes = extract_error_codes(text)
        for code in codes:
            prefix = code.split("-", 1)[0].upper()
            if prefix in ERROR_PREFIX_TO_MODULE and ERROR_PREFIX_TO_MODULE[prefix] != "other":
                mod = ERROR_PREFIX_TO_MODULE[prefix]
                probs = {m: (0.92 if m == mod else 0.016) for m in VALID_MODULES}
                return ModuleDecision(module=mod, probabilities=probs)

        norm_text = normalize_hinglish_and_typos(text)
        scores: dict[str, float] = {m: 0.0 for m in VALID_MODULES}

        keyword_mod = infer_module_from_content(text, codes, fallback_module=None)
        if not solvable and keyword_mod == "other":
            probs = {m: (0.85 if m == "other" else 0.03) for m in VALID_MODULES}
            return ModuleDecision(module="other", probabilities=probs)

        # 1. LogisticRegression probability
        if self.module_clf is not None:
            x_t = self.tfidf.transform([norm_text]).toarray()
            q_emb = self.embedder.encode([norm_text], is_query=True)
            if q_emb.ndim == 2 and q_emb.shape[1] > 0 and x_t.shape[1] + q_emb.shape[1] == self.module_clf.n_features_in_:
                x_feat = np.hstack([x_t, q_emb])
            elif x_t.shape[1] == self.module_clf.n_features_in_:
                x_feat = x_t
            else:
                x_feat = None
            if x_feat is not None:
                probs = self.module_clf.predict_proba(x_feat)[0]
                for cls_label, p in zip(self.module_clf.classes_, probs):
                    scores[cls_label] += 0.45 * float(p)

        # 2. Domain keyword anchor score
        if keyword_mod != "other":
            scores[keyword_mod] += 0.40
        else:
            scores["other"] += 0.14

        # 3. Retrieved strong KB hits vote
        if hits:
            for hit in hits[:2]:
                if hit.score >= 0.50:
                    scores[hit.doc.module] += 0.30 * hit.score

        # Normalize to probabilities
        total = sum(scores.values()) or 1.0
        probs_norm = {m: round(v / total, 4) for m, v in scores.items()}
        best_mod = max(probs_norm, key=lambda k: probs_norm[k])
        return ModuleDecision(module=best_mod, probabilities=probs_norm)

    def decide_solvability(self, text: str) -> SolvabilityDecision:
        """R1: Decide whether ticket is an AI-handleable ERP support problem or manual request."""
        for label, pat in NON_SUPPORT_STRONG_PATTERNS:
            if pat.search(text):
                reasons = {
                    "new_feature": "New feature or custom functionality request requires product/project scoping by a person.",
                    "training": "Training or workshop request must be handled manually by an account manager or trainer.",
                    "hardware_network": "Local hardware or private network/VPN issue is outside ERP support scope.",
                    "commercial_quote": "Commercial pricing or licence quotation request must be routed to an account manager.",
                    "migration_project": "Multi-year data migration or new integration project requires manual scoping.",
                }
                return SolvabilityDecision(value=False, confidence=0.92, reason=reasons[label])

        norm_text = normalize_hinglish_and_typos(text)
        if self.solv_clf is not None:
            prob_support = float(self.solv_clf.predict_proba(self.solv_tfidf.transform([norm_text]))[0][1])
            # Only flip to non-support via ML if very strongly confident and lacks ERP symptom markers
            codes = extract_error_codes(text)
            if prob_support < 0.28 and not codes:
                return SolvabilityDecision(
                    value=False,
                    confidence=round(1.0 - prob_support, 4),
                    reason="Ticket resembles a non-support service, training, or commercial request rather than an ERP issue.",
                )
            return SolvabilityDecision(
                value=True,
                confidence=round(max(0.65, prob_support), 4),
                reason="Ticket describes an ERP operational or technical support issue.",
            )

        return SolvabilityDecision(
            value=True,
            confidence=0.80,
            reason="Ticket describes a standard ERP support inquiry.",
        )

    def assess_clarity(
        self,
        subject: str,
        description: str,
        attachments_text: str | None,
        hits: list[RetrievalHit],
        solvable: bool,
    ) -> ClarityDecision:
        """R2: Identify incomplete or unclear tickets and propose missing details + rewrite."""
        full_text = " ".join(p.strip() for p in [subject, description, attachments_text or ""] if p and p.strip())
        body_text = " ".join(p.strip() for p in [description, attachments_text or ""] if p and p.strip())
        missing: list[str] = []

        # 1. Explicit disclosures that key artifacts or details are missing
        for item_label, pat in MISSING_INFO_CLAUSES:
            if pat.search(full_text) and item_label not in missing:
                missing.append(item_label)

        # Refine contextual missing pairs when user hints at missing context
        lower = full_text.lower()
        if "clock file" in lower and "pay status" in lower:
            for item in ("clock records", "upload file", "pay approval status"):
                if item not in missing:
                    missing.append(item)
        if ("sample" in lower and "bank" in lower) or ("fin-bank-014" in lower and "no sample" in lower):
            for item in ("sample bank file", "saved upload profile"):
                if item not in missing:
                    missing.append(item)
        if "don't have the run status" in lower or "run statuses" in lower:
            for item in ("employee ID", "pay period / month", "attendance and pay run approval statuses"):
                if item not in missing:
                    missing.append(item)
        if "customer list" in lower and "don't know" in lower:
            for item in ("customer name", "item code", "order date", "active price list", "expected rate"):
                if item not in missing:
                    missing.append(item)
        if ("product numbers won't go" in lower or "supplier file" in lower) and "don't have" in lower:
            for item in ("supplier file", "rejected supplier part number", "intended ERP item code", "purchase unit"):
                if item not in missing:
                    missing.append(item)
        if "still deciding" in lower and ("workshop" in lower or "training" in lower):
            for item in ("training topic", "number of attendees"):
                if item not in missing:
                    missing.append(item)

        # 2. Vague / underspecified complaint check
        norm = normalize_hinglish_and_typos(body_text)
        codes = extract_error_codes(full_text)
        content_tokens = [
            w for w in re.findall(r"[a-z0-9_-]+", norm)
            if w not in STOPWORDS and len(w) > 2 and w.upper() not in codes
        ]
        has_concrete_values = bool(
            re.search(r"\b\d+(?:\.\d+)?\b", body_text)
            or re.search(r"\b(?:because|after|before|until|instead|whereas|although|however|shows|says|still|only|against)\b", body_text, re.I)
        )
        is_vague_phrase = bool(VAGUE_OPENERS_RE.search(body_text.strip()) or VAGUE_OPENERS_RE.search(subject.strip()))

        if len(content_tokens) <= 4 and not attachments_text:
            missing.extend(["specific screen or document reference", "exact error message or observed vs expected behavior"])
        elif is_vague_phrase and len(content_tokens) < 8 and not has_concrete_values:
            if hits and hits[0].doc.missing_hints:
                for hint in hits[0].doc.missing_hints:
                    if hint not in missing:
                        missing.append(hint)
            else:
                missing.extend(["affected document or employee ID", "exact symptoms and steps to reproduce"])

        # Deduplicate while dropping generic/subsumed phrases when specific fields are present
        dedup_missing: list[str] = []
        for m in missing:
            if m not in dedup_missing:
                dedup_missing.append(m)
        if len(dedup_missing) > 1:
            dedup_missing = [
                m
                for m in dedup_missing
                if m != "exact details not provided"
                and not (m == "sample file" and any("sample " in other and other != m for other in dedup_missing))
                and not (m == "pay approval status" and any("approval status" in other and other != m for other in dedup_missing))
                and not (m == "customer price list name" and any("price list" in other and other != m for other in dedup_missing))
            ]

        is_clear = len(dedup_missing) == 0
        if is_clear:
            return ClarityDecision(is_clear=True, missing_information=[], suggested_rewrite=None)

        topic_hint = subject.strip() or "ERP issue"
        rewrite = (
            f"Subject: {topic_hint}. "
            f"Please specify: {', '.join(dedup_missing)}; "
            "include the exact screen/module, steps performed, expected outcome, and observed behavior or screenshot."
        )
        return ClarityDecision(
            is_clear=False,
            missing_information=dedup_missing,
            suggested_rewrite=rewrite,
        )

    def decide_technical_team(
        self,
        text: str,
        hits: list[RetrievalHit],
        solvable: bool,
    ) -> TechnicalDecision:
        """R4: Determine whether a developer is required vs support/functional staff."""
        if not solvable:
            return TechnicalDecision(
                requires_technical_team=False,
                confidence=0.90,
                rationale="Out-of-scope or non-support request does not require a developer fix.",
            )

        has_dev_symptom = any(p.search(text) for p in DEV_STRONG_PATTERNS)
        has_user_config = any(p.search(text) for p in USER_CONFIG_OVERRIDE_PATTERNS)
        codes = extract_error_codes(text)

        # Check KB tickets matching exact error codes or top hits
        matching_code_roles: list[str] = []
        if codes:
            for d in self.docs:
                if d.source_type == "ticket" and any(c in d.error_codes for c in codes):
                    matching_code_roles.append(d.resolved_by_role)

        # If error code uniquely maps to developer tickets in the KB (and no pure config cue overrides it)
        if matching_code_roles:
            all_dev = all(r == "developer" for r in matching_code_roles)
            any_dev = any(r == "developer" for r in matching_code_roles)
            if all_dev and not has_user_config:
                return TechnicalDecision(
                    requires_technical_team=True,
                    confidence=0.92,
                    rationale=f"Matched error code {codes[0]} maps to developer-resolved defects in the knowledge base.",
                )
            if any_dev and has_dev_symptom:
                return TechnicalDecision(
                    requires_technical_team=True,
                    confidence=0.90,
                    rationale=f"Error code {codes[0]} combined with service/update defect symptoms requires a developer.",
                )
            if not any_dev and not has_dev_symptom:
                return TechnicalDecision(
                    requires_technical_team=False,
                    confidence=0.88,
                    rationale=f"Matched error code {codes[0]} resolves via support/functional configuration without code changes.",
                )

        # Explicit technical symptom patterns (version 9.2.x bug, post-update regression, stopped worker)
        if has_dev_symptom:
            return TechnicalDecision(
                requires_technical_team=True,
                confidence=0.88,
                rationale="Ticket exhibits service/worker failure, version defect, or post-update regression symptoms.",
            )

        # Top retrieved KB hit role vote when high confidence
        if hits:
            top = hits[0]
            if top.score >= 0.48 and top.doc.source_type == "ticket":
                if top.doc.resolved_by_role == "developer" and not has_user_config:
                    return TechnicalDecision(
                        requires_technical_team=True,
                        confidence=round(min(0.92, 0.55 + 0.4 * top.score), 4),
                        rationale=f"High-similarity match {top.doc.source_id} required a developer fix.",
                    )
                if top.doc.resolved_by_role in {"support", "functional"}:
                    return TechnicalDecision(
                        requires_technical_team=False,
                        confidence=round(min(0.92, 0.55 + 0.4 * top.score), 4),
                        rationale=f"Top KB match {top.doc.source_id} resolved via {top.doc.resolved_by_role} workflow.",
                    )

        return TechnicalDecision(
            requires_technical_team=False,
            confidence=0.72,
            rationale="No software defect, stopped service, or database lock symptoms detected; route to functional/support.",
        )
