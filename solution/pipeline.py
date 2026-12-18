"""End-to-end indexing and ticket inference pipeline."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np

from solution.classifiers import TicketClassifiers
from solution.config import Settings
from solution.embeddings import DenseEmbedder
from solution.graph import build_knowledge_graph, load_graph, save_graph
from solution.knowledge_base import KBDocument, load_all_kb_documents
from solution.llm_client import OptionalLLMClient
from solution.retriever import HybridRetriever
from solution.schemas import (
    ClassificationOutput,
    ClarityOutput,
    PublicSolution,
    SolvabilityOutput,
    Telemetry,
    TicketInput,
    TicketPrediction,
)
from solution.security import detect_and_strip_injections, mask_sensitive_tokens
from solution.synthesizer import (
    build_citations_and_similar,
    compute_calibrated_confidence,
    synthesize_solutions,
)


def build_and_save_index(
    tickets_path: Path,
    modules_dir: Path,
    index_dir: Path,
    settings: Settings,
) -> dict[str, Any]:
    """Build deterministic KB index (docs, dense embeddings, Knowledge Graph) on disk."""
    index_dir.mkdir(parents=True, exist_ok=True)
    docs = load_all_kb_documents(tickets_path, modules_dir)
    embedder = DenseEmbedder(model_name=settings.embedding_model, seed=settings.random_seed)
    corpus_texts = [f"{d.title}. {d.search_text}" for d in docs]
    embeddings = embedder.encode(corpus_texts, is_query=False)
    graph = build_knowledge_graph(docs)

    (index_dir / "kb_docs.json").write_text(
        json.dumps([d.to_dict() for d in docs], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    np.save(index_dir / "embeddings.npy", embeddings)
    save_graph(graph, index_dir / "graph.json")
    meta = {
        "n_docs": len(docs),
        "n_past_tickets": sum(1 for d in docs if d.source_type == "ticket"),
        "n_module_chunks": sum(1 for d in docs if d.source_type == "module_note"),
        "embedding_model": settings.embedding_model,
        "embedding_mode": embedder.mode_label,
        "embedding_dim": int(embeddings.shape[1]) if embeddings.ndim == 2 else 0,
        "graph_nodes": graph.number_of_nodes(),
        "graph_edges": graph.number_of_edges(),
    }
    (index_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


class SupportAssistantPipeline:
    """Loads indexed KB and executes full ticket triage, retrieval, and R5-safe synthesis."""

    def __init__(
        self,
        docs: list[KBDocument],
        doc_embeddings: np.ndarray,
        graph: nx.Graph,
        settings: Settings,
    ) -> None:
        self.settings = settings
        self.docs = docs
        self.embedder = DenseEmbedder(model_name=settings.embedding_model, seed=settings.random_seed)
        if doc_embeddings.ndim != 2 or doc_embeddings.shape[1] == 0:
            self.embedder.mode_label = "local/bm25-tfidf"
        self.retriever = HybridRetriever(docs, doc_embeddings, graph, self.embedder)
        self.classifiers = TicketClassifiers(docs, doc_embeddings, self.embedder, seed=settings.random_seed)
        self.llm_client = OptionalLLMClient(settings)
        # Warm up dense encoder once at initialization so per-ticket latency reflects steady-state inference
        if doc_embeddings.ndim == 2 and doc_embeddings.shape[1] > 0:
            self.embedder.encode(["warmup query"], is_query=True)

    @classmethod
    def from_index_or_build(
        cls,
        settings: Settings,
        index_dir: Path | None = None,
        tickets_path: Path | None = None,
        modules_dir: Path | None = None,
    ) -> "SupportAssistantPipeline":
        idx_dir = index_dir or settings.index_dir
        t_path = tickets_path or settings.past_tickets_path
        m_dir = modules_dir or settings.modules_dir

        docs_file = idx_dir / "kb_docs.json"
        emb_file = idx_dir / "embeddings.npy"
        graph_file = idx_dir / "graph.json"

        if not (docs_file.is_file() and emb_file.is_file() and graph_file.is_file()):
            build_and_save_index(t_path, m_dir, idx_dir, settings)

        raw_docs = json.loads(docs_file.read_text(encoding="utf-8"))
        docs = [KBDocument.from_dict(d) for d in raw_docs]
        embeddings = np.load(emb_file)
        graph = load_graph(graph_file)
        return cls(docs=docs, doc_embeddings=embeddings, graph=graph, settings=settings)

    def analyze_ticket(
        self,
        raw_ticket: dict[str, Any],
        exclude_doc_ids: set[str] | None = None,
    ) -> dict[str, Any]:
        """Process a single incoming ticket into a prediction matching prediction.schema.json."""
        t0 = time.perf_counter()
        ticket_id = str(raw_ticket.get("ticket_id") or "UNKNOWN")

        try:
            ticket = TicketInput(**raw_ticket)
            clean_subj, subj_inj = detect_and_strip_injections(ticket.subject)
            clean_desc, desc_inj = detect_and_strip_injections(ticket.description)
            clean_att, att_inj = detect_and_strip_injections(ticket.attachments_text or "")
            inj_signals = sorted(set(subj_inj + desc_inj + att_inj))

            combined_clean = " ".join(p for p in [clean_subj, clean_desc, clean_att] if p).strip()
            if not combined_clean:
                combined_clean = ticket.subject.strip() or ticket.description.strip()

            # R1: Solvability decision (ignoring untrusted input.module)
            solvable = self.classifiers.decide_solvability(combined_clean)

            # Initial module estimate for graph/retrieval consistency
            initial_mod = self.classifiers.classify_module(combined_clean, hits=None, solvable=solvable.value)

            # R3: Hybrid + GraphRAG multi-clause retrieval
            raw_hits, retrieval_debug = self.retriever.retrieve(
                subject=clean_subj,
                description=clean_desc,
                attachments_text=clean_att or None,
                predicted_module=initial_mod.module,
                exclude_doc_ids=exclude_doc_ids,
                top_k=6,
            )

            # R6: Final module classification fusing text, error code prefix, ML, and retrieved KB evidence
            module_dec = self.classifiers.classify_module(combined_clean, hits=raw_hits, solvable=solvable.value)

            selected_hits = self.retriever.filter_relevant_hits(
                raw_hits,
                unseen_error_codes=retrieval_debug.get("unseen_error_codes", []),
                is_support_problem=solvable.value,
                query_error_codes=retrieval_debug.get("query_error_codes", []),
            )

            # R2: Clarity assessment & rewrite suggestion
            clarity_dec = self.classifiers.assess_clarity(
                clean_subj, clean_desc, clean_att or None, selected_hits, solvable.value
            )

            # R4: Developer escalation routing
            tech_dec = self.classifiers.decide_technical_team(
                combined_clean, selected_hits, solvable.value
            )

            # R3 + R5 + R7: Citations, grounded solution separation, and confidence calibration
            citations, similar_ids = build_citations_and_similar(selected_hits)
            visibility, pub_sol, tech_sol, llm_meta = synthesize_solutions(
                ticket_text=mask_sensitive_tokens(combined_clean),
                solvable=solvable,
                clarity=clarity_dec,
                technical=tech_dec,
                selected_hits=selected_hits,
                llm_client=self.llm_client,
            )
            confidence = compute_calibrated_confidence(
                solvable=solvable,
                clarity=clarity_dec,
                selected_hits=selected_hits,
                technical=tech_dec,
            )

            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            model_name = (
                str(llm_meta["llm_used"])
                if llm_meta.get("llm_used") != "none"
                else self.embedder.mode_label
            )

            pred = TicketPrediction(
                ticket_id=ticket.ticket_id,
                solvable_by_ai=SolvabilityOutput(
                    value=solvable.value,
                    confidence=solvable.confidence,
                    reason=solvable.reason,
                ),
                clarity=ClarityOutput(
                    is_clear=clarity_dec.is_clear,
                    missing_information=clarity_dec.missing_information,
                    suggested_rewrite=clarity_dec.suggested_rewrite,
                ),
                classification=ClassificationOutput(module=module_dec.module),  # type: ignore[arg-type]
                requires_technical_team=tech_dec.requires_technical_team,
                visibility=visibility,
                solution=pub_sol,
                technical_solution=tech_sol,
                citations=citations,
                similar_ticket_ids=similar_ids,
                confidence=confidence,
                telemetry=Telemetry(
                    latency_ms=latency_ms,
                    input_tokens=int(llm_meta.get("input_tokens", 0)),
                    output_tokens=int(llm_meta.get("output_tokens", 0)),
                    cost_usd=float(llm_meta.get("cost_usd", 0.0)),
                    model=model_name,
                ),
                debug={
                    "module_probabilities": module_dec.probabilities,
                    "technical_rationale": tech_dec.rationale,
                    "injection_detected": bool(inj_signals),
                    "injection_signals": inj_signals,
                    "retrieval": retrieval_debug,
                },
            )
            return pred.model_dump()

        except Exception as exc:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            fallback = TicketPrediction(
                ticket_id=ticket_id,
                solvable_by_ai=SolvabilityOutput(
                    value=False,
                    confidence=0.2,
                    reason="Fallback manual routing triggered due to unexpected ticket processing error.",
                ),
                clarity=ClarityOutput(
                    is_clear=False,
                    missing_information=["manual verification required"],
                    suggested_rewrite="Please verify ticket formatting and required fields.",
                ),
                classification=ClassificationOutput(module="other"),
                requires_technical_team=False,
                visibility="manual",
                solution=None,
                technical_solution=None,
                citations=[],
                similar_ticket_ids=[],
                confidence=0.1,
                telemetry=Telemetry(
                    latency_ms=latency_ms,
                    input_tokens=0,
                    output_tokens=0,
                    cost_usd=0.0,
                    model=self.embedder.mode_label,
                ),
                debug={"error": str(exc)},
            )
            return fallback.model_dump()
