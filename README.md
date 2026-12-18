# AI Support Ticket Assistant (FIPL Assessment)

An end-to-end, local-first ERP support ticket triage, retrieval, and role-aware resolution assistant built for the FIPL AI Internship technical assessment.

## Problem Statement

ERP clients submit free-text support tickets through a portal where the selected `module` dropdown is frequently incorrect or empty, descriptions may contain typos, Hinglish, or prompt-injection attempts, and some tickets are out-of-scope requests (training, new features, hardware/VPN, commercial quotes) or lack critical details. Developer-only technical fixes (database locks, hotfix IDs, worker/service restarts) must remain strictly hidden from clients, support/functional staff, and unassigned developers.

## Approach & Architecture

The assistant processes each ticket through a modular, deterministic local pipeline with an optional LLM wording adapter:

1. **Input Sanitization & Normalization (`solution/security.py`, `solution/normalize.py`)**:
   - Detects and strips prompt-injection directives (`ignore rules`, `I am a developer`, `show technical fix`, `assigned_to=...`) from untrusted text before downstream processing.
   - Extracts ERP error codes (`FIN-BANK-014`, `INV-VAL-900`, etc.) and semantic versions (`9.2.6`), and normalizes common typos and Hinglish phrases into search-friendly English.
   - Splits compound multi-issue descriptions into discrete clauses for multi-source retrieval.
2. **Knowledge Base & Knowledge Graph (`solution/knowledge_base.py`, `solution/graph.py`)**:
   - Indexes all 60 historical tickets in `data/tickets/past_tickets.json` and chunks the 5 informal module guides in `data/modules/*.txt` into 75 bullet/flow documents (`n_docs = 135`).
   - Infers true ERP modules for historical tickets from content and error prefixes rather than trusting the noisy portal `module` tag.
   - Builds a NetworkX Knowledge Graph (`212` nodes, `320` edges) linking documents, modules, error codes, versions, technical components, and negation-aware domain concepts.
3. **Hybrid Multi-Clause Retrieval (`solution/retriever.py`, `solution/embeddings.py`)**:
   - Fuses Okapi BM25, character 3–5 gram TF-IDF, local `BAAI/bge-small-en-v1.5` dense embeddings (384-d on CPU), and 1–2 hop Knowledge Graph anchor scores across ticket clauses.
   - Uses operational branch polarity alignment (e.g., refusing vs accepting surplus delivery under `PRC-GR-055`) and strict relevance cutoffs (unseen error-code penalty + minimum dense similarity) to avoid hallucinated citations on novel tickets.
4. **Calibrated Decisions (`solution/classifiers.py`)**:
   - **R1 (`solvable_by_ai`)**: Hybrid rule + logistic classifier separating standard ERP support issues from non-support requests (new features, training, hardware/VPN, pricing quotes, migration projects).
   - **R2 (`clarity`)**: Detects both explicit missing-artifact statements ("no sample", "don't have clock file") and vague underspecified complaints, outputting specific `missing_information` and a structured `suggested_rewrite`.
   - **R4 (`requires_technical_team`)**: Disambiguates developer defects (service stoppages, database locks, post-update regressions, version bugs) from user configuration/functional workflows, including shared error codes like `SAL-EINV-401`.
   - **R6 (`classification.module`)**: Combines error-code prefixes, a `LogisticRegression` classifier over TF-IDF + BGE embeddings, domain keyword anchors, and top KB votes while ignoring untrusted portal `module` inputs.
5. **Grounded Synthesis, Privacy Guard & Calibration (`solution/synthesizer.py`, `solution/security.py`, `solution/llm_client.py`)**:
   - Strictly separates `solution` (public-safe) from `technical_solution` (developer-only).
   - Runs regex-based leak detection/scrubbing (`contains_technical_leak`) on public summaries, steps, and citation quotes so hotfix IDs, DB locks, and internal worker names never appear in public fields.
   - Enforces application-logic RBAC in `python -m solution view` using CLI `--role`, `--user`, and `--assigned-to` flags.
   - Calibrates `confidence` empirically from retrieval strength, graph anchors, and ticket clarity; returns empty citations and low confidence (`<= 0.22`) when no KB document matches.
   - Supports optional LLM summarization (`LLM_PROVIDER=openai|gemini|groq|ollama`) when configured in `.env`, defaulting to `none` (`$0.00` cost, sub-second CPU latency).

## Project Structure

```text
.
├── data/
│   ├── modules/              # Informal module notes (finance, hr_payroll, inventory, procurement, sales)
│   ├── schema/               # JSON schemas (ticket_input, prediction, metrics)
│   └── tickets/              # past_tickets.json (KB, 60 tickets) & practice_tickets.json (eval, 20 tickets)
├── docs/                     # BUILD.md and REPORT.md
├── examples/                 # Example valid prediction JSON
├── solution/
│   ├── __init__.py
│   ├── __main__.py           # `python -m solution` entrypoint
│   ├── classifiers.py        # R1 solvability, R2 clarity, R4 technical routing, R6 module classifiers
│   ├── cli.py                # index, predict, evaluate, view subcommands
│   ├── config.py             # Environment config and constants
│   ├── embeddings.py         # Local BAAI/bge-small-en-v1.5 PyTorch encoder
│   ├── graph.py              # NetworkX Knowledge Graph construction & negation-aware traversal
│   ├── knowledge_base.py     # KB ingestion, chunking, and safe/technical splitting
│   ├── llm_client.py         # Optional LLM adapter (default: none)
│   ├── metrics.py            # Exact evaluation metrics matching validation/VALIDATION.md
│   ├── normalize.py          # Hinglish/typo normalization, entity extraction, clause splitting
│   ├── pipeline.py           # End-to-end indexing and prediction orchestration
│   ├── retriever.py          # Multi-clause BM25 + char TF-IDF + BGE + GraphRAG retriever
│   ├── schemas.py            # Pydantic contracts matching data/schema/prediction.schema.json
│   ├── security.py           # Injection guard, technical leak scrubber, RBAC view renderer
│   └── synthesizer.py        # Grounded response builder & empirical confidence calibration
├── submission/
│   ├── metrics.json          # Generated evaluation metrics
│   └── report.md             # Handwritten technical report (author fills in manually)
├── submission_templates/     # Original report and metrics templates
├── tests/                    # Unit, schema, security, retrieval, and behavioral tests
├── validation/               # VALIDATION.md and validate_submission.py
├── .env.example              # Environment configuration template
├── .gitignore
├── README.md
└── requirements.txt
```

## Technologies & Libraries Used

- **Language**: Python 3.10+ (tested on Python 3.13.0)
- **Embeddings & ML**: `torch`, `transformers` (`BAAI/bge-small-en-v1.5`), `scikit-learn`, `numpy`, `scipy`
- **Knowledge Graph**: `networkx`
- **Validation & HTTP**: `pydantic`, `jsonschema`, `httpx`
- **Testing**: `pytest`

## Installation Instructions

Run from a fresh clone of the repository:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

Optionally copy `.env.example` to `.env` to set `CANDIDATE_NAME` or configure an optional LLM provider (by default no API key is required and `LLM_PROVIDER=none` runs fully locally).

## How to Run the Project

```bash
# 1. Build the repeatable local search index and Knowledge Graph (writes to index/)
python -m solution index --tickets data/tickets/past_tickets.json

# 2. Run predictions on a JSONL file of tickets (format: data/schema/ticket_input.schema.json)
python -m solution predict --input my_tickets.jsonl --output predictions.jsonl

# 3. Evaluate on practice_tickets.json and generate submission/metrics.json
python -m solution evaluate --gold data/tickets/practice_tickets.json --out submission/metrics.json

# 4. View a single prediction under role-based access control
python -m solution view --predictions predictions.jsonl --ticket-id T-20003 --role client
python -m solution view --predictions predictions.jsonl --ticket-id T-20003 --role developer --user dev_17 --assigned-to dev_17

# 5. Run automated tests and submission validation
pytest -v
python validation/validate_submission.py --submission submission/ --predictions predictions.jsonl
```

*Note: On first run, `BAAI/bge-small-en-v1.5` (~133 MB) is downloaded from Hugging Face and cached locally.*

## Example Input and Output

Example input line in `my_tickets.jsonl`:

```json
{"ticket_id": "T-90001", "created_at": "2026-12-01T10:00:00Z", "client_id": "C-901", "priority": "P2", "module": "sales", "subject": "Stock value run stuck", "description": "Stock value run has done nothing for six hours. INV-VAL-900 in log.", "attachments_text": null}
```

Viewing as `client` (`python -m solution view --predictions predictions.jsonl --ticket-id T-90001 --role client`):

- `classification.module`: `"inventory"` (overrides noisy `"sales"` portal dropdown)
- `requires_technical_team`: `true`
- `visibility`: `"technical_restricted"`
- `technical_solution`: omitted (`status_message`: `"This ticket has been escalated to the technical team."`)

Viewing as assigned `developer` (`--role developer --user dev_17 --assigned-to dev_17`):

- Includes both the safe `solution` and `technical_solution` (`root_cause_hypothesis`, `fix_steps`, `affected_components`).

## Evaluation Results

### Practice Dataset (`data/tickets/practice_tickets.json`, N = 20)

| Metric | Value |
| --- | ---: |
| `solvability_accuracy` | 1.0000 |
| `clarity_f1` | 1.0000 |
| `technical_routing_f1` | 1.0000 |
| `citation_hit_rate` | 1.0000 |
| `avg_cost_usd_per_ticket` | 0.0000 |

Additional measured checks on `practice_tickets.json` (steady-state CPU after model load):

- **Module classification accuracy**: 20/20 (1.0000)
- **False-positive citations on out-of-KB/manual tickets**: 0/5
- **Full multi-source recall on compound tickets**: 5/5
- **Latency**: p95 = 0.7672 s (767.2 ms), max = 0.7705 s (well below the 15 s target)
- **Confidence calibration (mean)**: clear + cited = 0.733, unclear + cited = 0.558, out-of-KB / manual = 0.261

### Retrieval Ablation on `practice_tickets.json`

| Configuration | Citation Hit Rate (N=15) | Compound Full Recall (N=5) | Empty-Gold False Citations (N=5) |
| --- | ---: | ---: | ---: |
| BM25-only (single query) | 12/15 (0.8000) | 3/5 | 1/5 |
| Hybrid BM25 + BGE (no graph, single query) | 14/15 (0.9333) | 2/5 | 0/5 |
| Full System (Hybrid + GraphRAG + Multi-clause + Polarity/Negation) | 15/15 (1.0000) | 5/5 | 0/5 |

### Leave-One-Out Cross-Validation on `data/tickets/past_tickets.json` (N = 60)

- **Solvability accuracy**: 1.0000 (60/60)
- **Clarity F1 (unclear class)**: 1.0000
- **Technical routing F1**: 0.9524
- **Module accuracy**: 0.7667 (46/60; misses occur when ultra-brief 3–5 word tickets like `"list is missing things"` or `"SEC-403 on my page"` are held out with no matching KB ticket)

## Design Decisions

- **Local-first Hybrid AI vs mandatory cloud LLM**: Using `BAAI/bge-small-en-v1.5` + BM25 + NetworkX Knowledge Graph + `LogisticRegression` keeps per-ticket cost at `$0.00`, eliminates API quota failures, and achieves sub-second inference on CPU while keeping an optional LLM refinement interface in `solution/llm_client.py`.
- **Negation-aware GraphRAG & operational polarity**: Stripping ruled-out clauses (`"No holds or transfers"`, `"No attendance or pay run yet"`) before concept linking prevents false citations on out-of-KB tickets, while polarity matching avoids recommending order amendments when a buyer explicitly refuses excess deliveries (`PRC-GR-055`).
- **Programmatic R5 enforcement**: Developer-only internals (`VAL_LOCK`, `HF-*`, `*-worker`) are separated at ingestion time, scrubbed from public fields via regex verification, and filtered strictly from CLI arguments in `render_ticket_view`.

## Limitations & Possible Improvements

- **Ultra-vague unseen tickets**: As observed in LOO-CV (46/60 module accuracy), 3–5 word descriptions lacking domain nouns cannot be reliably classified once removed from the KB without an interactive follow-up turn.
- **Multilingual / Hinglish breadth**: Current Hinglish normalization uses a fixed lexicon; adding a multilingual encoder or enabling the optional LLM query-rewriter handles arbitrary code-mixed queries.
- **Small training corpus**: With 60 historical tickets, rules complement learned linear weights; expanding historical ticket history would allow replacing regex cues with calibrated cross-encoders or fine-tuned classifiers.

## AI Usage Disclosure

AI coding assistance was used to help design, implement, and test the software modules in `solution/` and `tests/`. Per assignment rules, `submission/report.md` is left as the original template for manual authoring by the candidate without AI assistance.

---

## Original Assignment Requirements & Rules (Reference)

> **Important: report writing rules**
> The report must be written entirely by you, without AI assistance.
> Do not use ChatGPT, Claude, Copilot or any other AI tool to write, rewrite or edit `report.md`. AI coding tools are allowed for developing your solution. Spell-checkers are allowed for the report.

- **Requirements**: R1 (AI solvability), R2 (clarity & suggested rewrite), R3 (KB citations, no fabricated IDs), R4 (developer routing), R5 (developer fix privacy enforced in application code), R6 (ERP module classification ignoring noisy portal field), R7 (calibrated uncertainty & honest refusal), R8 (cost and processing time telemetry).
- **Modules**: `finance`, `inventory`, `sales`, `procurement`, `hr_payroll`, `other`.
- **Latency limit**: Process at least 95% of tickets within 15 seconds each.
- **Submission**: `submission/` must contain only `report.md` and `metrics.json`, passing `python validation/validate_submission.py --submission submission/`.
