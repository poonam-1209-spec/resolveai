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
Stack: FastAPI, SQLAlchemy/SQLite, LangGraph, LangChain + Groq, sentence-transformers, FAISS.

## Run (Windows PowerShell, Python 3.11+)
    cd backend
    py -m venv .venv
    .venv\Scripts\python -m pip install -r requirements.txt
    copy .env.example .env
    .venv\Scripts\python -m uvicorn app.main:api --reload

Open http://localhost:8000 (API docs at /docs), then upload the files in `sample_policies`.
Tests: `.venv\Scripts\python -m pytest`

## Limitations
- No authentication: run locally only, with fictional data.
- Nothing is sent to customers; approval only records the decision.
- Redaction covers only emails and long numbers.
- Similarity thresholds are untuned; citations and the false-claim check are not a groundedness guarantee.
- Without a Groq key, classification is keyword rules and drafts are labelled templates.

## Not yet built
React dashboard, charts, evaluation set, Docker, LICENSE, screenshots.
