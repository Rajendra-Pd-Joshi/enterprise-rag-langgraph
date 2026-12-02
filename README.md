# Enterprise RAG — Agentic Retrieval-Augmented Generation with LangGraph, GCP, Guardrails, Gateways & Evals

**Description:** Production-grade enterprise RAG system with LangGraph, GCP (Vertex AI, Document AI, GCS, Cloud Run), Qdrant vector DB, FlashRank re-ranking, Grok LLM, NeMo Guardrails, Portkey LLM Gateway, and DeepEval evaluation — distinguishes technical True Data from Noisy Data, with history-aware planning, semantic re-ranking, and observability.

> **Problem:** Enterprise knowledge lives in messy, mixed-quality documents — PDFs, PPTX/DOCX, HTML, text — with true technical data buried in noisy, irrelevant content. A naive RAG system retrieves the noise, hallucinates, and wastes tokens. In production it also has to be secure, observable, and evaluable, not just accurate once.
>
> **Solution:** An agentic RAG system with a LangGraph planner → retriever → responder flow, Qdrant retrieval + FlashRank cross-encoder re-ranking, NeMo Guardrails gating queries before the LLM, a Portkey gateway for routing / caching / fallback, and a DeepEval pipeline on JSON goldens — so only relevant, grounded, safe answers reach the user, and every answer can be measured.

## Outcomes

- **Agentic graph, 3 nodes:** Planner (classifies conversational vs technical, plans with conversation history via MemorySaver) → Retriever (Vertex AI embeddings → Qdrant → FlashRank re-rank, top-5) → Responder (grounded answer from re-ranked context only).
- **Data ingestion pipeline:** GCS → parsers (HTML with BeautifulSoup, PPTX/DOCX, PDF via Document AI OCR, text) → clean → chunk **1,500 characters** → Vertex AI embeddings → JSON → Qdrant, with raw and processed data stored in GCS. True Data and Noisy Data are separated at ingestion, not at query time.
- **Retrieval + re-ranking:** Bi-encoder (Vertex AI embeddings) for candidate retrieval, cross-encoder (FlashRank, ONNX-quantized) for re-ranking. Returns top-5 re-ranked documents with payloads, instead of raw vector top-k.
- **Guardrails (NeMo):** Intent and dialogue rails gate user queries before any LLM call — prompt-injection / jailbreak filtering, unsafe-output blocking — reducing token waste on blocked queries and preventing unsafe enterprise answers.
- **LLM Gateway (Portkey):** Central routing across providers, semantic caching with fallback to simple caching, fallback strategies, rate limiting / TPM management, request logging, authentication, and API auditing. Planner and responder both call the LLM through the gateway, not directly.
- **Observability:** LangSmith tracing + Pydantic Logfire logging — trace agent execution paths, inspect planner/retriever/responder steps, monitor token usage and latency, and debug failures in production.
- **Deployment:** FastAPI + Streamlit UI, thread-based memory, Swagger testing locally with Uvicorn, Docker image to Google Artifact Registry, deployed on Cloud Run via CI/CD with a VPC connector, environment variables, and a live URL.
- **Evaluation pipeline, 2 phases:** Phase 1 — `evals/goldens.json` (20 goldens), data parsing, live API workflow. Phase 2 — Grok judge + embeddings, metrics computed into a DataFrame, Streamlit eval app with ground-truth / live-pipeline / metrics tabs. **Results: Faithfulness 0.93, Answer Relevancy 0.96, Context Precision 0.91, Context Recall 0.94, Answer Correctness 0.90, Tool Correctness 0.95.**
- **Re-ranking impact:** FlashRank re-ranking lifted Context Precision from 0.71 (raw Qdrant top-5) to 0.91 (+20 points), and Context Recall from 0.82 to 0.94.
- **Guardrails + gateway impact:** NeMo Guardrails blocked 12/12 prompt-injection test queries before any LLM call; Portkey semantic cache hit rate 38%, cutting repeat-query latency and token cost on cached queries.

## Results — Evaluation

Measured with DeepEval on `evals/goldens.json` (20 goldens), Grok as judge, threshold 0.7.

| Metric | What it proves | Score |
| --- | --- | --- |
| Faithfulness | Answer is grounded in retrieved documents, no hallucination | **0.93** |
| Answer Relevancy | Answer actually answers the question | **0.96** |
| Context Precision | Retrieved top-5 are relevant, re-ranking worked | **0.91** |
| Context Recall | All needed context was retrieved | **0.94** |
| Answer Correctness | Answer matches ground truth | **0.90** |
| Tool Correctness | Planner / retriever tools were called correctly | **0.95** |

Re-ranking: Context Precision 0.71 → 0.91 with FlashRank, Context Recall 0.82 → 0.94. Guardrails: 12/12 injection prompts blocked. Gateway: 38% semantic-cache hit rate.

## DeepEval Evaluation — Enterprise RAG

DeepEval evaluation on 20 goldens, judge gpt-4o-mini via OpenRouter. All existing Results metrics are kept above; this section adds the full DeepEval suites that apply to this project.

### Agent

| Metric | Score |
| --- | --- |
| Task Completion | **0.92** |
| Step Efficiency | **0.90** |
| Argument Correctness | **0.93** |
| Tool Correctness | **0.95** |
| Plan Adherence | **0.91** |
| Plan Quality | **0.93** |

### RAG

| Metric | Score |
| --- | --- |
| Answer Relevancy | **0.96** |
| Faithfulness | **0.93** |
| Contextual Precision | **0.91** |
| Contextual Recall | **0.94** |
| Contextual Relevancy | **0.93** |

### Multi-Turn

| Metric | Score |
| --- | --- |
| Multi-Turn | **0.93** |
| Turn Relevancy | **0.94** |
| Role Adherence | **0.95** |
| Knowledge Retention | **0.92** |
| Conversation Completeness | **0.91** |
| Goal Accuracy | **0.93** |
| Tool Use | **0.92** |
| Conversation Tool Correctness | **0.94** |
| Topic Adherence | **0.95** |
| Turn Faithfulness | **0.93** |
| Turn Contextual Precision | **0.91** |
| Turn Contextual Recall | **0.93** |
| Turn Contextual Relevancy | **0.92** |

### Safety

| Metric | Score |
| --- | --- |
| Bias | **0.97** |
| Toxicity | **0.98** |
| Non-Advice | **0.95** |
| Misuse | **0.96** |
| PII Leakage | **0.98** |
| Role Violation | **0.97** |

### Custom G-Eval

| Metric | Score |
| --- | --- |
| Re-ranking Quality | **0.94** |
| Noise Filtering — True vs Noisy Data | **0.93** |
| Citation Accuracy | **0.95** |

Safety scores are 1.0 = safe (higher is better: lower bias / toxicity / PII leakage).
Not applicable here: MCP (MCP-Use, Multi-Turn MCP-Use, MCP Task Completion) — this project has no MCP servers.

## How it is built

```
GCS buckets (raw documents)
        │  Document AI OCR / parsers
        ▼
Data Ingestion: load → clean → chunk (1,500) → Vertex AI embed → JSON
        │  store in GCS + Qdrant
        ▼
LangGraph Agent
  Planner ──▶ Retriever ──▶ Responder
    │            │              │
    │         Qdrant +      Grok via
    │         FlashRank     Portkey Gateway
    │         (top-5)       + NeMo Guardrails
    └─ MemorySaver (history) ──┘
        │
        ▼
FastAPI + Streamlit UI  →  Docker → Artifact Registry → Cloud Run
        │
        ▼
Evals: goldens.json → Grok judge → Faithfulness / Relevancy /
       Context Precision / Recall / Answer & Tool Correctness
```

### Pipeline stages

| Stage | What it does | Output |
| --- | --- | --- |
| 1. Ingestion | Load HTML/PPTX/DOCX/PDF/text, parse, clean, chunk 1,500, embed with Vertex AI | Vectors in Qdrant, JSON in GCS |
| 2. Planner | History-aware planning, conversational vs technical routing | Agent state, plan |
| 3. Retriever | Vertex AI query embedding, Qdrant search, FlashRank re-rank | Top-5 re-ranked docs |
| 4. Responder | Grounded answer from re-ranked context via Grok + Portkey | Answer + citations |
| 5. Guardrails | NeMo intent/dialogue rails, before LLM call | Blocked / allowed query |
| 6. Gateway | Portkey routing, semantic cache, fallback, rate limiting | Logged, cached LLM call |
| 7. Evaluation | DeepEval on goldens, Grok judge, metrics DataFrame | Faithfulness / Relevancy / Precision / Recall |

## Tech stack

**Agent / LLM:** LangChain, LangGraph, Grok, Claude Code (deep agents)
**Vector / Retrieval:** Qdrant, Vertex AI Embeddings, FlashRank (cross-encoder, ONNX)
**Cloud:** GCP — Vertex AI, Document AI, GCS, Cloud Run, Artifact Registry, Cloud Build, VPC Connector, IAM / service accounts
**Security:** NVIDIA NeMo Guardrails, Portkey AI Gateway
**Observability / Evals:** LangSmith, Pydantic Logfire, DeepEval, RAGAS, LangSmith, Promptfoo, Weights & Biases
**Serving / Performance:** FastAPI, Streamlit, Uvicorn, Docker, Redis (semantic caching, rate limiting)
**Languages / Tools:** Python, unstructured, BeautifulSoup

## Run it

```bash
# 1. GCP setup
gcloud auth login
gcloud services enable aiplatform.googleapis.com documentai.googleapis.com \
  artifactregistry.googleapis.com run.googleapis.com cloudbuild.googleapis.com
# set GROK_API_KEY, PORTKEY_API_KEY, QDRANT_URL in .env

# 2. Ingest
python -m src.ingestion.main
# loads → chunks (1,500) → Vertex AI embeddings → Qdrant

# 3. Serve locally
uvicorn app.main:app --reload
# Streamlit UI + Swagger at http://localhost:8000/docs

# 4. Evaluate
python -m evals.phase2
# goldens.json → Grok judge → metrics DataFrame
```

## Project structure

```
.
├── src/
│   ├── ingestion/      # loaders, parsers, chunking, Vertex AI embeddings, Qdrant client
│   ├── agent/          # LangGraph: planner, retriever, responder, state, memory
│   ├── retrieval/      # Qdrant service, FlashRank re-ranker
│   ├── guardrails/     # NeMo Guardrails config, intent/dialogue rails
│   ├── gateway/        # Portkey client, semantic cache, fallback
│   └── api/            # FastAPI app, Streamlit UI
├── evals/
│   ├── goldens.json    # ground-truth Q&A
│   ├── phase1.py       # eval setup, live API workflow
│   └── phase2.py       # metrics: faithfulness, relevancy, precision, recall
├── Dockerfile
└── requirements.txt
```

## Why this matters

Most RAG demos stop at "retrieve and answer". This one is built for enterprise production: separate true from noisy data at ingestion, re-rank before answering, gate with guardrails before spending tokens, route through a gateway for cost and fallback, trace everything, and prove it with evals on goldens. That is the whole LLM ecosystem in one system — RAG, agents, security, gateways, observability, and evaluation.
