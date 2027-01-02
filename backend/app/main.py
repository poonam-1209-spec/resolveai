import hashlib
import io
import logging
import math
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Annotated

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from sqlalchemy import func, or_, text
from sqlalchemy.exc import IntegrityError, SQLAlchemyError

load_dotenv()

from . import rag, workflow
from .db import Audit, Chunk, PolicyDocument, ReviewAction, Session, Ticket, engine
from .schemas import (
    DocumentResponse,
    TicketCreate,
    TicketResponse,
    TicketReview,
    TicketUpdate,
)

logger = logging.getLogger("resolveai.api")
api = FastAPI(title="ResolveAI")
MAX_UPLOAD_BYTES = 5_000_000
SORT_FIELDS = {
    "id": Ticket.id,
    "created_at": Ticket.created_at,
    "updated_at": Ticket.updated_at,
    "priority": Ticket.priority,
    "status": Ticket.status,
    "category": Ticket.category,
}


@api.middleware("http")
async def request_logging(request: Request, call_next):
    started = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception as exc:
        logger.error("Request failed (%s)", type(exc).__name__)
        raise
    logger.info(
        "request method=%s path=%s status=%s duration_ms=%d",
        request.method,
        request.url.path,
        response.status_code,
        int((time.perf_counter() - started) * 1000),
    )
    return response


@api.exception_handler(RequestValidationError)
async def request_validation_error(_request: Request, exc: RequestValidationError):
    safe_errors = [
        {"loc": error.get("loc"), "msg": error.get("msg"), "type": error.get("type")}
        for error in exc.errors()
    ]
    return JSONResponse(status_code=422, content={"detail": safe_errors})


@api.exception_handler(SQLAlchemyError)
async def database_error(_request: Request, exc: SQLAlchemyError):
    logger.error("Database operation failed (%s)", type(exc).__name__)
    return JSONResponse(status_code=500, content={"detail": "A database operation failed"})


@api.exception_handler(Exception)
async def unexpected_error(_request: Request, exc: Exception):
    logger.error("Unexpected application error (%s)", type(exc).__name__)
    return JSONResponse(status_code=500, content={"detail": "An unexpected server error occurred"})


def ticket_view(ticket: Ticket) -> dict:
    return TicketResponse.model_validate(ticket).model_dump(mode="json")


def page_meta(page: int, page_size: int, total: int) -> dict:
    return {
        "page": page,
        "page_size": page_size,
        "total": total,
        "total_pages": math.ceil(total / page_size) if total else 0,
    }


def paged_values(page: int | None, page_size: int | None) -> tuple[bool, int, int]:
    paginated = page is not None or page_size is not None
    return paginated, page or 1, page_size or 25


def document_view(document: PolicyDocument) -> dict:
    return DocumentResponse(
        id=document.id,
        document=document.original_filename,
        title=document.title,
        file_type=document.file_type,
        uploaded_at=document.uploaded_at,
        version=document.version,
        processing_status=document.processing_status,
        processing_error=document.processing_error,
        processing_error_type=document.processing_error_type,
        processing_stage=document.processing_stage,
        processing_updated_at=document.processing_updated_at,
        chunks=document.chunk_count,
        status=document.status,
    ).model_dump(mode="json")


@api.get("/")
def home():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


def health_payload() -> dict:
    database_ok = True
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
    except SQLAlchemyError as exc:
        logger.error("Database health check failed (%s)", type(exc).__name__)
        database_ok = False
    configured = bool(os.getenv("GROQ_API_KEY") and os.getenv("GROQ_MODEL"))
    return {
        "status": "ok" if database_ok else "unhealthy",
        "database": "ok" if database_ok else "unavailable",
        "llm_configured": configured,
        "llm": "configured" if configured else "not_configured",
        "embeddings": rag.MODE,
    }


@api.get("/health")
def health():
    result = health_payload()
    if result["database"] != "ok":
        return JSONResponse(status_code=503, content=result)
    return result


@api.get("/api/health")
def api_health():
    return health_payload()


@api.post("/api/tickets", status_code=201, response_model=TicketResponse)
def create_ticket(body: TicketCreate):
    try:
        analysis = workflow.run(body.query)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except Exception as exc:
        logger.error("Ticket analysis failed (%s)", type(exc).__name__)
        raise HTTPException(503, "Ticket analysis is temporarily unavailable") from exc

    classification = analysis["classification"]
    with Session.begin() as session:
        ticket = Ticket(
            query=body.query,
            category=classification["category"],
            priority=classification["priority"],
            analysis=analysis,
            status="escalated" if analysis["escalation_reasons"] else "open",
        )
        session.add(ticket)
        session.flush()
        session.add(Audit(ticket_id=ticket.id, action="ai_draft", detail="AI draft generated"))
    logger.info("ticket_created ticket_id=%s", ticket.id)
    return ticket_view(ticket)


@api.get("/api/tickets/{ticket_id}", response_model=TicketResponse)
def get_ticket(ticket_id: int):
    with Session() as session:
        ticket = session.get(Ticket, ticket_id)
        if ticket is None:
            raise HTTPException(404, "Ticket not found")
        return ticket_view(ticket)


@api.get("/api/tickets")
def list_tickets(
    q: str = "",
    search: str | None = None,
    status: str = "",
    priority: str = "",
    category: str = "",
    page: Annotated[int | None, Query(ge=1)] = None,
    page_size: Annotated[int | None, Query(ge=1, le=100)] = None,
    sort_by: str = "id",
    sort_order: str = "desc",
):
    if sort_by not in SORT_FIELDS:
        raise HTTPException(400, "sort_by must be one of: id, created_at, updated_at, priority, status, category")
    if sort_order not in ("asc", "desc"):
        raise HTTPException(400, "sort_order must be 'asc' or 'desc'")
    query_text = search if search is not None else q
    with Session() as session:
        rows = session.query(Ticket)
        if query_text:
            rows = rows.filter(Ticket.query.contains(query_text, autoescape=True))
        if status:
            rows = rows.filter(Ticket.status == status)
        if priority:
            rows = rows.filter(Ticket.priority == priority)
        if category:
            rows = rows.filter(Ticket.category == category)
        total = rows.with_entities(func.count(Ticket.id)).scalar() or 0
        ordering = SORT_FIELDS[sort_by].desc() if sort_order == "desc" else SORT_FIELDS[sort_by].asc()
        paginated, current_page, current_size = paged_values(page, page_size)
        rows = rows.order_by(ordering, Ticket.id.desc())
        if paginated:
            tickets = rows.offset((current_page - 1) * current_size).limit(current_size).all()
            return {
                "items": [ticket_view(ticket) for ticket in tickets],
                "pagination": page_meta(current_page, current_size, total),
            }
        return [ticket_view(ticket) for ticket in rows.all()]


@api.patch("/api/tickets/{ticket_id}", response_model=TicketResponse)
def update_ticket(ticket_id: int, body: TicketUpdate):
    updates = body.model_dump(exclude_unset=True)
    with Session.begin() as session:
        ticket = session.get(Ticket, ticket_id)
        if ticket is None:
            raise HTTPException(404, "Ticket not found")
        previous_status = ticket.status
        for field, value in updates.items():
            setattr(ticket, field, value)
        ticket.updated_at = datetime.now(timezone.utc)
        session.add(Audit(
            ticket_id=ticket.id,
            action="ticket_updated",
            detail=", ".join(sorted(updates)),
            previous_status=previous_status,
            new_status=ticket.status,
        ))
    logger.info("ticket_updated ticket_id=%s fields=%s", ticket_id, ",".join(sorted(updates)))
    return ticket_view(ticket)


@api.post("/api/tickets/{ticket_id}/review", response_model=TicketResponse)
def review_ticket(ticket_id: int, body: TicketReview):
    with Session.begin() as session:
        ticket = session.get(Ticket, ticket_id)
        if ticket is None:
            raise HTTPException(404, "Ticket not found")

        old_response, old_status = ticket.final_response, ticket.status
        if body.decision in ("approve", "edit"):
            ticket.final_response = body.text if body.decision == "edit" else ticket.analysis["draft"]
            ticket.status = "approved"
        elif body.decision == "reject":
            ticket.final_response, ticket.status = None, "open"
        elif body.decision == "escalate":
            ticket.status = "escalated"
        else:
            ticket.status = "resolved"

        session.add(ReviewAction(
            ticket_id=ticket.id,
            action=body.decision,
            reviewer_id=body.reviewer_id,
            previous_response=old_response,
            updated_response=ticket.final_response,
            comments=body.comments,
            previous_status=old_status,
            new_status=ticket.status,
        ))
        session.add(Audit(
            ticket_id=ticket.id,
            action=body.decision,
            detail=body.comments,
            reviewer_id=body.reviewer_id,
            previous_response=old_response,
            updated_response=ticket.final_response,
            comments=body.comments,
            previous_status=old_status,
            new_status=ticket.status,
        ))
    logger.info("ticket_reviewed ticket_id=%s action=%s", ticket_id, body.decision)
    return ticket_view(ticket)


@api.get("/api/tickets/{ticket_id}/audit")
def ticket_audit(ticket_id: int):
    with Session() as session:
        if session.get(Ticket, ticket_id) is None:
            raise HTTPException(404, "Ticket not found")
        records = (
            session.query(Audit)
            .filter(Audit.ticket_id == ticket_id)
            .order_by(Audit.id.asc())
            .all()
        )
        return [{
            "id": row.id,
            "ticket_id": row.ticket_id,
            "action": row.action,
            "reviewer_id": row.reviewer_id,
            "previous_response": row.previous_response,
            "updated_response": row.updated_response,
            "comments": row.comments,
            "previous_status": row.previous_status,
            "new_status": row.new_status,
            "created_at": row.created_at.isoformat(),
        } for row in records]


@api.get("/api/analytics")
def analytics():
    with Session() as session:
        count = lambda column: dict(session.query(column, func.count()).group_by(column).all())
        statuses = count(Ticket.status)
        risk_score = Ticket.analysis["risk_assessment"]["score"].as_integer()
        observed_scores = [
            row[0]
            for row in session.query(risk_score).filter(risk_score.is_not(None)).all()
        ]
        risk_distribution = {"Low": 0, "Moderate": 0, "High": 0, "Critical": 0}
        for score in observed_scores:
            band = "Low" if score <= 24 else "Moderate" if score <= 49 else "High" if score <= 74 else "Critical"
            risk_distribution[band] += 1
        latency = Ticket.analysis["latency_ms"].as_integer()
        average_latency = session.query(func.avg(latency)).filter(latency.is_not(None)).scalar()
        review_outcomes = count(ReviewAction.action)
        sentiment = Ticket.analysis["classification"]["sentiment"].as_string()
        today = datetime.now(timezone.utc).date()
        trend_start = today - timedelta(days=13)
        event_date = func.date(Audit.created_at)
        trend_events = session.query(event_date, Audit.action, Audit.new_status).filter(
            Audit.created_at >= trend_start,
            or_(
                Audit.action.in_(("escalate", "resolve")),
                Audit.new_status.in_(("escalated", "resolved")),
            ),
        ).all()
        event_counts: dict[tuple[str, str], int] = {}
        for date_value, action, new_status in trend_events:
            event_date_value = str(date_value)
            if action == "escalate" or new_status == "escalated":
                key = (event_date_value, "escalated")
                event_counts[key] = event_counts.get(key, 0) + 1
            if action == "resolve" or new_status == "resolved":
                key = (event_date_value, "resolved")
                event_counts[key] = event_counts.get(key, 0) + 1
        trend_dates = [(trend_start + timedelta(days=offset)).isoformat() for offset in range(14)]
        resolution_trend = [
            {"date": date_value, "count": event_counts.get((date_value, "resolved"), 0)}
            for date_value in trend_dates
        ]
        escalation_trend = [
            {"date": date_value, "count": event_counts.get((date_value, "escalated"), 0)}
            for date_value in trend_dates
        ]
        document_processing = count(PolicyDocument.processing_status)
        active_documents = session.query(func.count(PolicyDocument.id)).filter(
            PolicyDocument.status == "active",
            PolicyDocument.processing_status == "completed",
        ).scalar() or 0
        searchable_chunks = session.query(func.count(Chunk.id)).outerjoin(
            PolicyDocument, Chunk.policy_document_id == PolicyDocument.id
        ).filter(
            or_(
                Chunk.policy_document_id.is_(None),
                (
                    (PolicyDocument.status == "active")
                    & (PolicyDocument.processing_status == "completed")
                ),
            )
        ).scalar() or 0
        result = {
            "total_tickets": sum(statuses.values()),
            "pending_reviews": statuses.get("open", 0) + statuses.get("escalated", 0),
            "status": statuses,
        }
        result.update({
            key: count(getattr(Ticket, key))
            for key in ("category", "priority")
        })
        result.update({
            "risk_distribution": risk_distribution,
            "average_processing_time_ms": round(average_latency) if average_latency is not None else None,
            "review_outcomes": review_outcomes,
            "sentiment": count(sentiment),
            "escalation_trend": escalation_trend,
            "resolution_trend": resolution_trend,
            "document_processing": document_processing,
            "retrieval_health": {
                "ready": searchable_chunks > 0,
                "active_documents": active_documents,
                "searchable_chunks": searchable_chunks,
                "failed_documents": document_processing.get("failed", 0),
            },
        })
        return result


def validate_upload_name(filename: str | None) -> tuple[str, str]:
    if (
        not filename
        or len(filename) > 255
        or filename != filename.strip()
        or any(ch in filename for ch in ("/", "\\", "\x00", ":"))
        or any(ord(ch) < 32 for ch in filename)
    ):
        raise HTTPException(400, "A valid document filename is required")
    name = Path(filename).name
    extension = Path(name).suffix.lower()
    if extension not in (".txt", ".pdf"):
        raise HTTPException(415, "Only PDF and TXT documents are supported")
    return name, extension[1:]


@api.post("/api/documents", status_code=201, response_model=DocumentResponse)
def upload_document(file: UploadFile = File(...)):
    name, file_type = validate_upload_name(file.filename)
    allowed_mimes = {
        "txt": {"text/plain", "application/octet-stream", None},
        "pdf": {"application/pdf", "application/octet-stream", None},
    }
    if file.content_type not in allowed_mimes[file_type]:
        raise HTTPException(415, "The uploaded file type does not match a supported document")
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File exceeds the 5 MB limit")
    if not data:
        raise HTTPException(422, "Document is empty or unreadable")
    if file_type == "pdf" and not data.startswith(b"%PDF-"):
        raise HTTPException(422, "The uploaded file is not a valid PDF")
    if file_type == "txt" and b"\x00" in data:
        raise HTTPException(422, "The text document contains invalid binary data")
    digest = hashlib.sha256(data).hexdigest()

    try:
        with Session.begin() as session:
            duplicate = session.query(PolicyDocument).filter_by(content_hash=digest).first()
            if duplicate:
                if duplicate.processing_status != "failed":
                    raise HTTPException(
                        409,
                        "This document already exists and was not reprocessed; no duplicate was created.",
                    )
                if duplicate.file_type != file_type:
                    raise HTTPException(409, "The failed document's original file type does not match")
                name = duplicate.original_filename
                duplicate.processing_status = "processing"
                duplicate.processing_error = None
                duplicate.processing_error_type = None
                duplicate.processing_stage = "received"
                duplicate.processing_updated_at = datetime.now(timezone.utc)
                document_id = duplicate.id
                version = duplicate.version
            else:
                previous = (
                    session.query(PolicyDocument)
                    .filter_by(original_filename=name)
                    .order_by(PolicyDocument.version.desc())
                    .first()
                )
                version = previous.version + 1 if previous else 1
                document = PolicyDocument(
                    original_filename=name,
                    title=Path(name).stem,
                    file_type=file_type,
                    version=version,
                    processing_status="processing",
                    processing_stage="received",
                    processing_updated_at=datetime.now(timezone.utc),
                    status="inactive",
                    content_hash=digest,
                )
                session.add(document)
                session.flush()
                document_id = document.id
    except IntegrityError as exc:
        raise HTTPException(409, "This policy document version already exists") from exc

    set_document_processing(document_id, "processing", stage="extraction")
    try:
        pdf_pages = None
        if file_type == "pdf":
            from pypdf import PdfReader

            pdf_pages = [
                (page_number, page.extract_text() or "")
                for page_number, page in enumerate(PdfReader(io.BytesIO(data)).pages, start=1)
            ]
            extracted = "\n".join(page_text for _, page_text in pdf_pages)
        else:
            try:
                extracted = data.decode("utf-8-sig")
            except UnicodeDecodeError:
                try:
                    extracted = data.decode("cp1252")
                except UnicodeDecodeError as exc:
                    raise HTTPException(422, "Text document encoding is not supported") from exc
    except Exception as exc:
        if isinstance(exc, HTTPException):
            set_document_processing(
                document_id,
                "failed",
                stage="extraction",
                error=exc.detail,
                error_type=type(exc).__name__,
            )
            raise
        message = "PDF is corrupted or text extraction failed" if file_type == "pdf" else "Text decoding failed"
        set_document_processing(
            document_id,
            "failed",
            stage="extraction",
            error=message,
            error_type=type(exc).__name__,
        )
        logger.warning(
            "policy_processing_failed document_id=%s stage=extraction error_type=%s timestamp=%s",
            document_id,
            type(exc).__name__,
            datetime.now(timezone.utc).isoformat(),
        )
        raise HTTPException(422, "Document is corrupted or could not be extracted") from exc

    if not extracted.strip():
        set_document_processing(
            document_id,
            "failed",
            stage="extraction",
            error="No extractable text was found in the document",
            error_type="EmptyExtraction",
        )
        raise HTTPException(422, "Document contains no extractable text")

    set_document_processing(document_id, "processing", stage="chunking_embedding")
    try:
        chunks = rag.add_document(name, extracted, document_id=document_id, pages=pdf_pages)
    except OSError as exc:
        set_document_processing(
            document_id,
            "failed",
            stage="embedding",
            error="Embedding model could not be initialized or accessed",
            error_type=type(exc).__name__,
        )
        logger.warning(
            "policy_processing_failed document_id=%s stage=embedding error_type=%s timestamp=%s",
            document_id,
            type(exc).__name__,
            datetime.now(timezone.utc).isoformat(),
        )
        raise HTTPException(503, "Policy processing is temporarily unavailable") from exc
    except ValueError as exc:
        set_document_processing(
            document_id,
            "failed",
            stage="embedding",
            error="Embedding or chunk validation failed",
            error_type=type(exc).__name__,
        )
        logger.warning(
            "policy_processing_failed document_id=%s stage=embedding error_type=%s timestamp=%s",
            document_id,
            type(exc).__name__,
            datetime.now(timezone.utc).isoformat(),
        )
        raise HTTPException(503, "Embedding or chunk validation failed") from exc
    except SQLAlchemyError as exc:
        logger.error("Policy database write failed (%s)", type(exc).__name__)
        try:
            set_document_processing(
                document_id,
                "failed",
                stage="storage",
                error="Document chunks could not be saved to the database",
                error_type=type(exc).__name__,
            )
        except SQLAlchemyError as status_error:
            logger.error(
                "policy_processing_failed document_id=%s stage=storage error_type=%s timestamp=%s",
                document_id,
                type(status_error).__name__,
                datetime.now(timezone.utc).isoformat(),
            )
        raise HTTPException(500, "Document could not be saved") from exc
    except Exception as exc:
        set_document_processing(
            document_id,
            "failed",
            stage="indexing",
            error="Embedding or indexing failed",
            error_type=type(exc).__name__,
        )
        logger.warning(
            "policy_processing_failed document_id=%s stage=indexing error_type=%s timestamp=%s",
            document_id,
            type(exc).__name__,
            datetime.now(timezone.utc).isoformat(),
        )
        raise HTTPException(503, "Policy embedding or indexing failed") from exc

    persistence_error = False
    try:
        with Session.begin() as session:
            document = session.get(PolicyDocument, document_id)
            stored_chunks = session.query(func.count(Chunk.id)).filter_by(policy_document_id=document_id).scalar() or 0
            if stored_chunks != chunks or stored_chunks < 1:
                persistence_error = True
            else:
                session.query(PolicyDocument).filter(
                    PolicyDocument.original_filename == name,
                    PolicyDocument.id != document_id,
                    PolicyDocument.status == "active",
                ).update({"status": "inactive"})
                document.chunk_count = stored_chunks
                document.processing_error = None
                document.processing_error_type = None
                document.processing_stage = "completed"
                document.processing_updated_at = datetime.now(timezone.utc)
                document.processing_status = "completed"
                document.status = "active"
    except SQLAlchemyError as exc:
        logger.error(
            "policy_processing_failed document_id=%s stage=completion error_type=%s timestamp=%s",
            document_id,
            type(exc).__name__,
            datetime.now(timezone.utc).isoformat(),
        )
        try:
            set_document_processing(
                document_id,
                "failed",
                "Document completion status could not be saved",
                stage="completion",
                error_type=type(exc).__name__,
            )
        except SQLAlchemyError as status_error:
            logger.critical(
                "policy_processing_status_unavailable document_id=%s stage=completion error_type=%s timestamp=%s",
                document_id,
                type(status_error).__name__,
                datetime.now(timezone.utc).isoformat(),
            )
        raise HTTPException(500, "Document completion status could not be saved") from exc
    if persistence_error:
        set_document_processing(
            document_id,
            "failed",
            "Persisted chunk count did not match the generated chunk count",
            stage="storage_verification",
            error_type="ChunkCountMismatch",
        )
        raise HTTPException(500, "Document chunk persistence verification failed")
    logger.info("policy_uploaded document_id=%s version=%s chunks=%s", document_id, version, chunks)
    return document_view(document)


@api.post("/api/documents/{document_id}/reprocess", status_code=201, response_model=DocumentResponse)
def reprocess_document(document_id: int, file: UploadFile = File(...)):
    with Session() as session:
        document = session.get(PolicyDocument, document_id)
        if document is None:
            raise HTTPException(404, "Document not found")
        filename = document.original_filename
        expected_hash = document.content_hash
        document_type = document.file_type
        processing_status = document.processing_status

    if processing_status != "failed":
        raise HTTPException(409, "Only failed documents can be reprocessed")
    supplied_name, supplied_type = validate_upload_name(file.filename)
    if supplied_name != filename:
        raise HTTPException(409, "Reprocessing requires the document's original filename")
    if supplied_type != document_type:
        raise HTTPException(409, "Reprocessing requires the document's original file type")
    allowed_mimes = {
        "txt": {"text/plain", "application/octet-stream", None},
        "pdf": {"application/pdf", "application/octet-stream", None},
    }
    if file.content_type not in allowed_mimes[supplied_type]:
        raise HTTPException(415, "The uploaded file type does not match the document")
    uploaded_data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(uploaded_data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File exceeds the 5 MB limit")
    if not uploaded_data:
        raise HTTPException(422, "Document is empty or unreadable")
    if expected_hash and hashlib.sha256(uploaded_data).hexdigest() != expected_hash:
        raise HTTPException(409, "The reprocessing file does not match the stored failed document")
    if not expected_hash:
        with Session.begin() as session:
            session.get(PolicyDocument, document_id).content_hash = hashlib.sha256(uploaded_data).hexdigest()

    file.file.seek(0)
    return upload_document(file)


def set_document_processing(
    document_id: int,
    status: str,
    error: str | None = None,
    *,
    stage: str | None = None,
    error_type: str | None = None,
) -> None:
    processed_at = datetime.now(timezone.utc)
    with Session.begin() as session:
        document = session.get(PolicyDocument, document_id)
        if document is not None:
            document.processing_status = status
            document.processing_error = error
            document.processing_error_type = error_type
            document.processing_stage = stage
            document.processing_updated_at = processed_at
    logger.info(
        "policy_processing document_id=%s status=%s stage=%s error_type=%s timestamp=%s",
        document_id,
        status,
        stage or "unchanged",
        error_type or "none",
        processed_at.isoformat(),
    )


@api.get("/api/documents")
def list_documents(
    page: Annotated[int | None, Query(ge=1)] = None,
    page_size: Annotated[int | None, Query(ge=1, le=100)] = None,
    status: str = "",
):
    with Session() as session:
        rows = session.query(PolicyDocument)
        if status:
            if status not in {"active", "inactive"}:
                raise HTTPException(400, "status must be 'active' or 'inactive'")
            rows = rows.filter(PolicyDocument.status == status)
        total = rows.with_entities(func.count(PolicyDocument.id)).scalar() or 0
        paginated, current_page, current_size = paged_values(page, page_size)
        rows = rows.order_by(PolicyDocument.original_filename.asc(), PolicyDocument.version.desc())
        if paginated:
            documents = rows.offset((current_page - 1) * current_size).limit(current_size).all()
            return {
                "items": [document_view(document) for document in documents],
                "pagination": page_meta(current_page, current_size, total),
            }
        return [document_view(document) for document in rows.all()]


@api.get("/api/retrieval")
def retrieve_policy(
    query: Annotated[str, Query(min_length=3, max_length=4000)],
    k: Annotated[int, Query(ge=1, le=20)] = 3,
    document: str | None = None,
):
    try:
        sources = rag.search(query, k=k, document=document)
    except Exception as exc:
        logger.error(
            "policy_retrieval_failed stage=search error_type=%s timestamp=%s",
            type(exc).__name__,
            datetime.now(timezone.utc).isoformat(),
        )
        raise HTTPException(503, "Policy retrieval is temporarily unavailable") from exc
    return {"query": query, "count": len(sources), "sources": sources}


@api.delete("/api/documents/{name}")
def delete_document(name: str):
    with Session.begin() as session:
        document = (
            session.query(PolicyDocument)
            .filter_by(original_filename=name, status="active")
            .order_by(PolicyDocument.version.desc())
            .first()
        )
        if document is None:
            raise HTTPException(404, "Active document not found")
        document.status = "inactive"
    logger.info("policy_deactivated document_id=%s", document.id)
    return {"deleted": name, "version": document.version, "status": "inactive"}
