import hashlib
import logging
from datetime import datetime, timezone

from sqlalchemy import (
    JSON,
    DateTime,
    ForeignKey,
    Index,
    LargeBinary,
    MetaData,
    String,
    UniqueConstraint,
    create_engine,
    event,
    inspect,
    text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship, sessionmaker

from .config import database_url

logger = logging.getLogger(__name__)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


NAMING_CONVENTION = {
    "ix": "ix_%(table_name)s_%(column_0_name)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING_CONVENTION)

    pass


engine_options = {"pool_pre_ping": True}
if database_url().startswith("sqlite:"):
    engine_options["connect_args"] = {"check_same_thread": False}
engine = create_engine(database_url(), **engine_options)


@event.listens_for(engine, "connect")
def enable_sqlite_foreign_keys(connection, _record):
    if engine.dialect.name == "sqlite":
        cursor = connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()


Session = sessionmaker(engine, expire_on_commit=False)


class Ticket(Base):
    __tablename__ = "tickets"
    __table_args__ = (
        Index("ix_tickets_status_priority", "status", "priority"),
        Index("ix_tickets_category_created", "category", "created_at"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    query: Mapped[str] = mapped_column(String(4000), nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="open", nullable=False)
    category: Mapped[str] = mapped_column(String(80), nullable=False)
    priority: Mapped[str] = mapped_column(String(16), nullable=False)
    analysis: Mapped[dict] = mapped_column(JSON, nullable=False)
    final_response: Mapped[str | None] = mapped_column(String(6000))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False)
    audits: Mapped[list["Audit"]] = relationship(back_populates="ticket", order_by="Audit.id")
    reviews: Mapped[list["ReviewAction"]] = relationship(back_populates="ticket", order_by="ReviewAction.id")


class PolicyDocument(Base):
    __tablename__ = "policy_documents"
    __table_args__ = (
        UniqueConstraint("original_filename", "version", name="uq_policy_filename_version"),
        Index("ix_policy_documents_active", "status", "original_filename"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    file_type: Mapped[str] = mapped_column(String(16), nullable=False)
    uploaded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    version: Mapped[int] = mapped_column(default=1, nullable=False)
    processing_status: Mapped[str] = mapped_column(String(24), default="processing", nullable=False)
    processing_error: Mapped[str | None] = mapped_column(String(500))
    processing_error_type: Mapped[str | None] = mapped_column(String(100))
    processing_stage: Mapped[str | None] = mapped_column(String(40))
    processing_updated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    chunk_count: Mapped[int] = mapped_column(default=0, nullable=False)
    status: Mapped[str] = mapped_column(String(16), default="active", nullable=False)
    content_hash: Mapped[str | None] = mapped_column(String(64), unique=True)
    chunks: Mapped[list["Chunk"]] = relationship(back_populates="policy_document")


class Chunk(Base):
    __tablename__ = "chunks"
    __table_args__ = (Index("ix_chunks_policy_document", "policy_document_id"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    document: Mapped[str] = mapped_column(String(255), nullable=False)
    text: Mapped[str] = mapped_column(String, nullable=False)
    vector: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    policy_document_id: Mapped[int | None] = mapped_column(ForeignKey("policy_documents.id", ondelete="RESTRICT"))
    page_number: Mapped[int | None]
    chunk_index: Mapped[int] = mapped_column(default=0, nullable=False)
    embedding_model: Mapped[str] = mapped_column(String(100), default="unknown", nullable=False)
    embedding_dimension: Mapped[int] = mapped_column(default=0, nullable=False)
    policy_document: Mapped[PolicyDocument | None] = relationship(back_populates="chunks")


class Audit(Base):
    __tablename__ = "audit_logs"
    __table_args__ = (Index("ix_audit_ticket_created", "ticket_id", "created_at"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    ticket_id: Mapped[int] = mapped_column(ForeignKey("tickets.id", ondelete="RESTRICT"), nullable=False)
    action: Mapped[str] = mapped_column(String(32), nullable=False)
    detail: Mapped[str] = mapped_column(String, default="", nullable=False)
    reviewer_id: Mapped[str | None] = mapped_column(String(120))
    previous_response: Mapped[str | None] = mapped_column(String(6000))
    updated_response: Mapped[str | None] = mapped_column(String(6000))
    comments: Mapped[str] = mapped_column(String(2000), default="", nullable=False)
    previous_status: Mapped[str | None] = mapped_column(String(32))
    new_status: Mapped[str | None] = mapped_column(String(32))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    ticket: Mapped[Ticket] = relationship(back_populates="audits")


class ReviewAction(Base):
    __tablename__ = "review_actions"
    __table_args__ = (Index("ix_review_ticket_created", "ticket_id", "created_at"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    ticket_id: Mapped[int] = mapped_column(ForeignKey("tickets.id", ondelete="RESTRICT"), nullable=False)
    action: Mapped[str] = mapped_column(String(32), nullable=False)
    reviewer_id: Mapped[str | None] = mapped_column(String(120))
    previous_response: Mapped[str | None] = mapped_column(String(6000))
    updated_response: Mapped[str | None] = mapped_column(String(6000))
    comments: Mapped[str] = mapped_column(String(2000), default="", nullable=False)
    previous_status: Mapped[str | None] = mapped_column(String(32))
    new_status: Mapped[str | None] = mapped_column(String(32))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    ticket: Mapped[Ticket] = relationship(back_populates="reviews")


def _add_missing_columns(table: str, definitions: dict[str, str]) -> None:
    inspector = inspect(engine)
    if table not in inspector.get_table_names():
        return
    existing = {column["name"] for column in inspector.get_columns(table)}
    with engine.begin() as connection:
        for name, definition in definitions.items():
            if name not in existing:
                connection.execute(text(f'ALTER TABLE "{table}" ADD COLUMN "{name}" {definition}'))


def upgrade_schema() -> None:
    """Apply additive SQLite upgrades and import legacy chunks into policy history."""
    Base.metadata.create_all(engine)
    _add_missing_columns("tickets", {
        "updated_at": "DATETIME",
    })
    _add_missing_columns("chunks", {
        "policy_document_id": "INTEGER REFERENCES policy_documents(id) ON DELETE RESTRICT",
        "page_number": "INTEGER",
    })
    _add_missing_columns("audit_logs", {
        "reviewer_id": "VARCHAR(120)",
        "previous_response": "VARCHAR(6000)",
        "updated_response": "VARCHAR(6000)",
        "comments": "VARCHAR(2000) NOT NULL DEFAULT ''",
        "previous_status": "VARCHAR(32)",
        "new_status": "VARCHAR(32)",
    })
    _add_missing_columns("policy_documents", {
        "processing_error": "VARCHAR(500)",
        "processing_error_type": "VARCHAR(100)",
        "processing_stage": "VARCHAR(40)",
        "processing_updated_at": "DATETIME",
    })
    _add_missing_columns("chunks", {
        "chunk_index": "INTEGER NOT NULL DEFAULT 0",
        "embedding_model": "VARCHAR(100) NOT NULL DEFAULT 'unknown'",
        "embedding_dimension": "INTEGER NOT NULL DEFAULT 0",
    })

    if engine.dialect.name == "sqlite":
        with engine.begin() as connection:
            connection.execute(text("UPDATE tickets SET updated_at = created_at WHERE updated_at IS NULL"))
            connection.execute(text(
                "UPDATE policy_documents SET processing_status = 'completed' "
                "WHERE processing_status = 'complete'"
            ))
            legacy = connection.execute(text(
                "SELECT document, COUNT(*) AS chunk_count FROM chunks "
                "WHERE policy_document_id IS NULL GROUP BY document"
            )).all()
            for filename, chunk_count in legacy:
                result = connection.execute(text(
                    "SELECT id FROM policy_documents WHERE original_filename = :filename AND version = 1"
                ), {"filename": filename}).first()
                if result:
                    document_id = result[0]
                else:
                    extension = filename.rsplit(".", 1)[-1].lower() if "." in filename else "txt"
                    digest = hashlib.sha256(f"legacy:{filename}".encode()).hexdigest()
                    document_id = connection.execute(text(
                        "INSERT INTO policy_documents "
                        "(original_filename, title, file_type, uploaded_at, version, processing_status, "
                        "chunk_count, status, content_hash) "
                        "VALUES (:filename, :title, :file_type, :uploaded_at, 1, 'completed', :count, 'active', :hash)"
                    ), {
                        "filename": filename,
                        "title": filename.rsplit(".", 1)[0],
                        "file_type": extension,
                        "uploaded_at": utc_now().isoformat(),
                        "count": chunk_count,
                        "hash": digest,
                    }).lastrowid
                connection.execute(text(
                    "UPDATE chunks SET policy_document_id = :document_id "
                    "WHERE document = :filename AND policy_document_id IS NULL"
                ), {"document_id": document_id, "filename": filename})
        with engine.begin() as connection:
            connection.execute(text("CREATE INDEX IF NOT EXISTS ix_chunks_policy_document ON chunks(policy_document_id)"))
            connection.execute(text("CREATE INDEX IF NOT EXISTS ix_tickets_status_priority ON tickets(status, priority)"))
            connection.execute(text("CREATE INDEX IF NOT EXISTS ix_tickets_category_created ON tickets(category, created_at)"))
            connection.execute(text("CREATE INDEX IF NOT EXISTS ix_audit_ticket_created ON audit_logs(ticket_id, created_at)"))
    logger.info("Database schema is ready")


upgrade_schema()
