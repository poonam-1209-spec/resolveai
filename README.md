# ResolveAI
Intelligent Support. Faster Resolution. A human-reviewed support assistant (portfolio MVP).

**Problem:** agents lose time triaging complaints and finding policy. **Solution:** classify, retrieve, draft, then a human decides.

```mermaid
flowchart LR
 A[Validate]-->B[Classify]-->C[Retrieve]
 C-->|context|D[Generate]-->F[Checks and escalation]
 C-->|none|E[Insufficient]-->F
 F-->G[Human review]
```
Stack: FastAPI, SQLAlchemy/SQLite, LangGraph, LangChain + Groq, sentence-transformers, FAISS, and a responsive HTML/JavaScript dashboard.

## Run (Windows PowerShell, Python 3.11+)
    cd backend
    py -m venv .venv
    .venv\Scripts\python -m pip install -r requirements.txt
    copy .env.example .env
    .venv\Scripts\python -m uvicorn app.main:api --reload

Open http://localhost:8000 (API docs at /docs), then upload the files in `sample_policies`.
Tests: `.venv\Scripts\python -m pytest`

## Backend data and API
- SQLite schema upgrades run additively when the backend starts. Existing ticket, chunk, and audit records are retained; legacy chunks are associated with version 1 policy-document records.
- Back up `backend/resolveai.db` before deploying schema changes. The default database location can be changed with `DATABASE_URL`.
- Uploading changed content under the same filename creates a new policy version. The previous version stays in history but is no longer active for retrieval. Deleting a policy deactivates it rather than erasing its history.
- Document ingestion stores chunk vectors and chunk/page metadata in SQLite. FAISS is rebuilt from active, completed SQL chunks at retrieval time, so restart does not depend on a separate vector-index file. Processing state is `processing`, `completed`, or `failed`, with stage, error type, safe error text, and processing timestamp.
- A successfully processed identical upload returns HTTP 409 without overwriting it. Failed documents can be retried with `POST /api/documents/{id}/reprocess` using the original filename and matching file content; failed records are retained.
- `GET /api/tickets` and `GET /api/documents` retain their original array response when called without pagination parameters. Supplying `page` and/or `page_size` returns `{items, pagination}`. Both support up to 100 records per page.
- `PATCH /api/tickets/{id}` updates ticket status, category, or priority. `GET /api/tickets/{id}` returns a ticket, and `GET /api/tickets/{id}/audit` returns its audit history.
- `GET /health` reports database connectivity and non-sensitive LLM configuration status. `/api/health` remains available for the existing interface.
- `GET /api/retrieval?query=...&k=3` provides a direct retrieval check with source, chunk, page (for PDFs), semantic similarity, keyword score, and hybrid relevance.
- Interactive API documentation is available at `/docs`.

## Ticket intelligence and policy retrieval
- Retrieval combines persisted SentenceTransformer/FAISS semantic scores with keyword overlap. The FAISS index is rebuilt from active SQL chunks when searched, so SQLite remains the durable source of truth.
- Set `RAG_TOP_K` to configure the default number of retrieved chunks (1–20).
- Set `RAG_MIN_RELEVANCE_SCORE` (0–1, default `0.35`) to filter low-scoring hybrid results. Evaluate changes against the labeled dataset before tuning this threshold; the included dataset is small.
- PDF page numbers are retained with their chunks; TXT sources have no page number.
- Ticket analysis includes rule-based fallback classification, sentiment/urgency indicators, privacy-safe entity types, explicit unavailable confidence when the provider supplies no calibrated score, deterministic compliance findings, and an explainable 0–100 operational risk score.
- `RISK_ESCALATION_THRESHOLD` configures the risk score that adds a human-escalation reason (0–100).
- Deterministic compliance checks flag unverified completed actions, credential requests, and direct refund-policy contradictions. They substitute a safer draft and escalate; they are not a guarantee of complete legal or policy compliance.
- The HTML/JavaScript frontend has three connected screens: a dashboard with live workload metrics and policy status, a searchable/filterable ticket queue, and a ticket detail view with editable metadata, evidence, risk/compliance checks, review actions, and audit history. It is not a React application.
- Dashboard category/priority counts and 14-day resolution/escalation trends come from ticket and audit rows. Retrieval readiness and document-processing status are calculated from stored policy/chunk records; the dashboard refreshes every 30 seconds.

## Retrieval evaluation
- Run `cd backend` then `.venv\Scripts\python evaluate.py` to evaluate the labeled cases in `backend/evaluation/retrieval_cases.json`. The harness ingests the checked-in sample policies into a temporary SQLite database, measures standard Precision@3 (relevant returned results divided by 3), macro and micro precision among returned results, result fill rate, document-level Recall@3, no-evidence false positives, in-process API latency, and an automated unsupported-answer safety proxy. It prints per-case retrieved sources and scores; the temporary database is removed at exit.
- Evaluation defaults to the configured embedding mode (SentenceTransformers by default); use `EVAL_EMBEDDINGS=hash` for a fast offline smoke evaluation. The dataset is intentionally small and hand-labeled against fictional sample policies; these numbers are diagnostic, not a production-quality benchmark. The unsupported-answer rate only measures safe handling of labeled no-evidence cases and is not a human factuality evaluation.

## Limitations
- No authentication: run locally only, with fictional data.
- Nothing is sent to customers; approval only records the decision.
- PII redaction covers emails, common phone formats, long numeric identifiers, and labeled password/code values; it is pattern-based and not a complete DLP system.
- Similarity thresholds and risk points are heuristic, not calibrated metrics; citations and deterministic checks are not a groundedness guarantee.
- Classification confidence is reported as unavailable unless a calibrated source is implemented; no confidence is fabricated.
- Without a Groq key, classification is keyword rules and drafts are labelled templates.

## Not yet built
React/Vite frontend, advanced comparative time-series analytics, Docker deployment, LICENSE, screenshots, and calibrated classification confidence.
