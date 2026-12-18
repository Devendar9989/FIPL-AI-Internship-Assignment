"""Hybrid retrieval combining BM25, char-ngram TF-IDF, dense BGE embeddings, and Knowledge Graph."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

import networkx as nx
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from solution.embeddings import DenseEmbedder
from solution.graph import extract_concepts, score_graph_matches
from solution.knowledge_base import KBDocument
from solution.normalize import (
    extract_error_codes,
    normalize_hinglish_and_typos,
    split_clauses,
    tokenize_for_bm25,
)


@dataclass
class RetrievalHit:
    doc: KBDocument
    score: float
    dense_score: float
    bm25_score: float
    char_score: float
    graph_score: float
    matched_clause: str


class BM25Index:
    """Deterministic Okapi BM25 scorer over tokenized KB documents."""

    def __init__(self, tokenized_docs: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.n_docs = len(tokenized_docs)
        self.doc_freqs: list[Counter[str]] = [Counter(tokens) for tokens in tokenized_docs]
        self.doc_lens = [len(tokens) for tokens in tokenized_docs]
        self.avg_len = sum(self.doc_lens) / max(1, self.n_docs)

        df: Counter[str] = Counter()
        for counts in self.doc_freqs:
            for term in counts:
                df[term] += 1
        self.idf: dict[str, float] = {
            term: math.log(1.0 + (self.n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def score_all(self, query_tokens: list[str]) -> np.ndarray:
        scores = np.zeros(self.n_docs, dtype=np.float32)
        if not query_tokens or self.n_docs == 0:
            return scores
        for term in set(query_tokens):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for idx, counts in enumerate(self.doc_freqs):
                tf = counts.get(term, 0)
                if tf == 0:
                    continue
                denom = tf + self.k1 * (1.0 - self.b + self.b * (self.doc_lens[idx] / max(1.0, self.avg_len)))
                scores[idx] += idf * (tf * (self.k1 + 1.0)) / denom
        # Saturate BM25 into [0, 1) cleanly so scores fuse consistently across queries
        return scores / (scores + 4.0)


REFUSE_INTENT_RE = re.compile(
    r"\b(?:refuses?|reject(?:ed)?|sent away|send away|return the extra|unwanted|no change to|not accept|do not accept|leave .* unchanged)\b",
    re.I,
)
ACCEPT_INTENT_RE = re.compile(
    r"\b(?:should be accepted|keep more goods|accept all|amends? the order|increase(?:d)? order)\b",
    re.I,
)


def _polarity_adjustment(query_text: str, doc: KBDocument) -> float:
    """Align operational branch polarity (e.g. accept vs refuse extra delivery) across KB candidates."""
    q_refuse = bool(REFUSE_INTENT_RE.search(query_text))
    q_accept = bool(ACCEPT_INTENT_RE.search(query_text))
    doc_text = f"{doc.title} {doc.search_text}"
    d_refuse = bool(REFUSE_INTENT_RE.search(doc_text))
    d_accept = bool(ACCEPT_INTENT_RE.search(doc_text))

    if (q_refuse and d_accept) or (q_accept and d_refuse):
        return 0.55
    if (q_refuse and d_refuse) or (q_accept and d_accept):
        return 1.15
    return 1.0


class HybridRetriever:
    """Multi-clause hybrid retriever (BM25 + char TF-IDF + dense embeddings + Knowledge Graph)."""

    def __init__(
        self,
        docs: list[KBDocument],
        doc_embeddings: np.ndarray,
        graph: nx.Graph,
        embedder: DenseEmbedder,
    ) -> None:
        self.docs = docs
        self.doc_embeddings = doc_embeddings
        self.graph = graph
        self.embedder = embedder

        corpus_texts = [f"{d.title}. {d.search_text}" for d in docs]
        tokenized = [tokenize_for_bm25(t) for t in corpus_texts]
        self.bm25 = BM25Index(tokenized)

        self.char_vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            lowercase=True,
            sublinear_tf=True,
        )
        self.char_matrix = (
            self.char_vectorizer.fit_transform([normalize_hinglish_and_typos(t) for t in corpus_texts])
            if corpus_texts
            else None
        )

        self.known_error_codes: set[str] = {
            code.upper() for d in docs for code in d.error_codes
        }

    def retrieve(
        self,
        subject: str,
        description: str,
        attachments_text: str | None = None,
        predicted_module: str | None = None,
        exclude_doc_ids: set[str] | None = None,
        top_k: int = 5,
    ) -> tuple[list[RetrievalHit], dict[str, Any]]:
        """Retrieve ranked KB hits and deduplicated source citations with strict relevance gating."""
        if not self.docs:
            return [], {"graph_paths": [], "unseen_error_codes": [], "clauses": []}

        clauses = split_clauses(subject, description, attachments_text)
        if not clauses:
            return [], {"graph_paths": [], "unseen_error_codes": [], "clauses": []}

        full_text = clauses[0]
        query_codes = extract_error_codes(full_text)
        unseen_codes = [c for c in query_codes if c.upper() not in self.known_error_codes]
        query_concepts = extract_concepts(full_text)

        graph_scores_map, graph_paths = score_graph_matches(
            self.graph, full_text, predicted_module=predicted_module
        )

        # Encode all clauses in one batch on CPU for fast multi-issue matching
        norm_clauses = [normalize_hinglish_and_typos(c) for c in clauses]
        use_dense = self.doc_embeddings.shape[1] > 0 if self.doc_embeddings.ndim == 2 else False
        clause_embs = self.embedder.encode(norm_clauses, is_query=True) if use_dense else np.zeros((len(clauses), 0))

        n_docs = len(self.docs)
        best_combined = np.zeros(n_docs, dtype=np.float32)
        best_dense = np.zeros(n_docs, dtype=np.float32)
        best_bm25 = np.zeros(n_docs, dtype=np.float32)
        best_char = np.zeros(n_docs, dtype=np.float32)
        best_clause_idx = np.zeros(n_docs, dtype=np.int32)

        for c_idx, (raw_c, norm_c) in enumerate(zip(clauses, norm_clauses)):
            bm25_s = self.bm25.score_all(tokenize_for_bm25(raw_c))
            char_s = (
                cosine_similarity(self.char_vectorizer.transform([norm_c]), self.char_matrix).ravel().astype(np.float32)
                if self.char_matrix is not None
                else np.zeros(n_docs, dtype=np.float32)
            )
            dense_s = (
                np.clip(self.doc_embeddings @ clause_embs[c_idx], 0.0, 1.0).astype(np.float32)
                if use_dense and clause_embs.shape[1] > 0
                else char_s
            )

            # Full-query clause gets slight extra weight when multi-aspect context matters
            clause_weight = 1.0 if c_idx == 0 else 0.96
            if use_dense and clause_embs.shape[1] > 0:
                lexical_s = 0.65 * bm25_s + 0.35 * char_s
                base_s = (0.55 * dense_s + 0.45 * lexical_s) * clause_weight
            else:
                base_s = (0.60 * bm25_s + 0.40 * char_s) * clause_weight

            improved = base_s > best_combined
            best_combined = np.where(improved, base_s, best_combined)
            best_dense = np.where(improved, dense_s, best_dense)
            best_bm25 = np.where(improved, bm25_s, best_bm25)
            best_char = np.where(improved, char_s, best_char)
            best_clause_idx = np.where(improved, c_idx, best_clause_idx)

        hits: list[RetrievalHit] = []
        for idx, doc in enumerate(self.docs):
            if exclude_doc_ids and doc.doc_id in exclude_doc_ids:
                continue
            g_score = float(graph_scores_map.get(doc.doc_id, 0.0))
            base = float(best_combined[idx])
            d_val = float(best_dense[idx])
            b_val = float(best_bm25[idx])
            ch_val = float(best_char[idx])

            # Graph anchor bonus plus module consistency check
            final = 0.78 * base + 0.22 * g_score

            # Penalize candidates carrying a DIFFERENT known error code when query has an unseen error code
            if unseen_codes and doc.error_codes:
                if not any(c in doc.error_codes for c in query_codes):
                    final *= 0.45
            elif query_codes and not unseen_codes:
                if any(c in doc.error_codes for c in query_codes):
                    final = min(1.0, final + 0.16)
                elif doc.source_type == "module_note":
                    # Module notes may document the same rule without printing the raw error code string
                    for code in query_codes:
                        prefix = code.split("-", 1)[0].upper()
                        if (
                            (prefix == "FIN" and doc.module == "finance")
                            or (prefix == "INV" and doc.module == "inventory")
                            or (prefix == "SAL" and doc.module == "sales")
                            or (prefix == "PRC" and doc.module == "procurement")
                            or (prefix == "HR" and doc.module == "hr_payroll")
                        ):
                            final = min(1.0, final + 0.08)
                            break

            # Operational polarity / branch alignment (e.g., refuse vs accept excess delivery)
            final *= _polarity_adjustment(full_text, doc)

            # Mild module consistency bonus instead of hard suppression so pass-1 uncertainty cannot lock out true matches
            if predicted_module and predicted_module != "other" and doc.module == predicted_module:
                final = min(1.0, final + 0.04)

            # Require minimum content alignment when no error code or concept anchor matched
            if g_score == 0.0 and b_val < 0.22 and d_val < 0.70:
                final *= 0.70

            hits.append(
                RetrievalHit(
                    doc=doc,
                    score=round(min(1.0, max(0.0, final)), 4),
                    dense_score=round(d_val, 4),
                    bm25_score=round(b_val, 4),
                    char_score=round(ch_val, 4),
                    graph_score=round(g_score, 4),
                    matched_clause=clauses[int(best_clause_idx[idx])],
                )
            )

        hits.sort(key=lambda h: h.score, reverse=True)
        debug_info = {
            "clauses": clauses,
            "query_error_codes": query_codes,
            "unseen_error_codes": unseen_codes,
            "query_concepts": query_concepts,
            "graph_paths": graph_paths,
            "top_candidates": [
                {
                    "doc_id": h.doc.doc_id,
                    "source_id": h.doc.source_id,
                    "score": h.score,
                    "dense": h.dense_score,
                    "bm25": h.bm25_score,
                    "graph": h.graph_score,
                }
                for h in hits[:6]
            ],
        }
        return hits[:top_k], debug_info

    @staticmethod
    def filter_relevant_hits(
        hits: list[RetrievalHit],
        unseen_error_codes: list[str],
        is_support_problem: bool,
        query_error_codes: list[str] | None = None,
        min_primary_score: float = 0.50,
        min_secondary_score: float = 0.56,
        max_citations: int = 3,
    ) -> list[RetrievalHit]:
        """Select deduplicated citations above relevance cutoff, refusing weak/hallucinated matches."""
        if not is_support_problem or not hits:
            return []

        known_code_matched = bool(query_error_codes) and not bool(unseen_error_codes)
        selected: list[RetrievalHit] = []
        seen_source_ids: set[str] = set()

        for hit in hits:
            if hit.doc.source_id in seen_source_ids:
                continue
            if not hit.doc.is_support_problem:
                continue

            threshold = min_primary_score if not selected else min_secondary_score
            if unseen_error_codes:
                threshold = max(threshold, 0.58)

            # Without a matching KB error code, require strong semantic density (>=0.70) so unrelated module issues do not false-match
            has_exact_code = bool(query_error_codes and any(c in hit.doc.error_codes for c in query_error_codes))
            if not has_exact_code and hit.dense_score < 0.70:
                continue

            if hit.graph_score == 0.0 and hit.bm25_score < 0.24 and hit.dense_score < 0.74:
                continue

            if hit.score >= threshold:
                selected.append(hit)
                seen_source_ids.add(hit.doc.source_id)
            if len(selected) >= max_citations:
                break

        return selected
