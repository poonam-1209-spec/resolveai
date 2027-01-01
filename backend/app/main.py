import io
from pathlib import Path
from typing import Literal
from dotenv import load_dotenv
load_dotenv()
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy import func
from . import rag, workflow
from .db import Audit, Chunk, Session, Ticket

api = FastAPI(title="ResolveAI")

class NewTicket(BaseModel):
    query: str = Field(min_length=5, max_length=4000)

class Review(BaseModel):
    decision: Literal["approve", "edit", "reject", "escalate", "resolve"]
    text: str = Field("", max_length=6000)

def view(t: Ticket) -> dict:
    return {k: getattr(t, k) for k in ("id", "query", "status", "category", "priority", "analysis", "final_response", "created_at")}

@api.get("/")
def home():
    return FileResponse(Path(__file__).parent / "static" / "index.html")

@api.get("/api/health")
def health():
    return {"status": "ok", "llm_configured": workflow.llm() is not None, "embeddings": rag.MODE}

@api.post("/api/tickets", status_code=201)
def create(body: NewTicket):
    try:
        a = workflow.run(body.query)
    except ValueError as e:
        raise HTTPException(422, str(e))
    c = a["classification"]
    with Session.begin() as s:
        t = Ticket(query=body.query, category=c["category"], priority=c["priority"], analysis=a,
                   status="escalated" if a["escalation_reasons"] else "open")
        s.add(t); s.flush()
        s.add(Audit(ticket_id=t.id, action="ai_draft", detail=a["draft"]))
    return view(t)

@api.get("/api/tickets")
def tickets(q: str = "", status: str = "", priority: str = "", category: str = ""):
    with Session() as s:
        rows = s.query(Ticket).filter(Ticket.query.contains(q, autoescape=True))
        for column, value in ((Ticket.status, status), (Ticket.priority, priority), (Ticket.category, category)):
            if value: rows = rows.filter(column == value)
        return [view(t) for t in rows.order_by(Ticket.id.desc())]

@api.post("/api/tickets/{ticket_id}/review")
def review(ticket_id: int, body: Review):
    with Session.begin() as s:
        t = s.get(Ticket, ticket_id)
        if not t: raise HTTPException(404, "Ticket not found")
        if body.decision == "edit" and not body.text.strip(): raise HTTPException(422, "Edited text is required")
        if body.decision in ("approve", "edit"):
            t.final_response = body.text if body.decision == "edit" else t.analysis["draft"]
            t.status = "approved"
        elif body.decision == "reject": t.final_response, t.status = None, "open"
        else: t.status = {"escalate": "escalated", "resolve": "resolved"}[body.decision]
        s.add(Audit(ticket_id=t.id, action=body.decision, detail=body.text))
    return view(t)

@api.get("/api/analytics")
def analytics():
    with Session() as s:
        count = lambda col: dict(s.query(col, func.count()).group_by(col).all())
        return {k: count(getattr(Ticket, k)) for k in ("status", "category", "priority")}

@api.post("/api/documents", status_code=201)
def upload(file: UploadFile):
    name, data = Path(file.filename or "").name, file.file.read(5_000_001)
    if not name.lower().endswith((".txt", ".pdf")): raise HTTPException(415, "Only PDF and TXT are supported")
    if len(data) > 5_000_000: raise HTTPException(413, "File exceeds 5 MB")
    try:
        if name.lower().endswith(".pdf"):
            from pypdf import PdfReader
            text = "\n".join(p.extract_text() or "" for p in PdfReader(io.BytesIO(data)).pages)
        else:
            text = data.decode("utf-8-sig")
        return {"document": name, "chunks": rag.add_document(name, text)}
    except OSError:
        raise HTTPException(503, "Embedding model unavailable")
    except Exception:
        raise HTTPException(422, "File is empty, corrupted or unreadable")

@api.get("/api/documents")
def documents():
    with Session() as s:
        return [{"document": d, "chunks": n} for d, n in s.query(Chunk.document, func.count()).group_by(Chunk.document)]

@api.delete("/api/documents/{name}")
def delete(name: str):
    with Session.begin() as s:
        if not s.query(Chunk).filter_by(document=name).delete(): raise HTTPException(404, "Document not found")
    return {"deleted": name}
