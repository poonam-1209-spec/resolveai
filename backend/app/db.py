import os
from datetime import datetime, timezone
from sqlalchemy import JSON, ForeignKey, LargeBinary, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

engine = create_engine(os.getenv("DATABASE_URL", "sqlite:///./resolveai.db"))
Session = sessionmaker(engine, expire_on_commit=False)
now = lambda: datetime.now(timezone.utc)

class Base(DeclarativeBase):
    id: Mapped[int] = mapped_column(primary_key=True)
    created_at: Mapped[datetime] = mapped_column(default=now)

class Ticket(Base):
    __tablename__ = "tickets"
    query: Mapped[str]
    status: Mapped[str] = mapped_column(default="open")
    category: Mapped[str]
    priority: Mapped[str]
    analysis: Mapped[dict] = mapped_column(JSON)  # classification, draft, sources
    final_response: Mapped[str | None]

class Chunk(Base):
    __tablename__ = "chunks"
    document: Mapped[str]
    text: Mapped[str]
    vector: Mapped[bytes] = mapped_column(LargeBinary)

class Audit(Base):
    __tablename__ = "audit_logs"
    ticket_id: Mapped[int] = mapped_column(ForeignKey("tickets.id"))
    action: Mapped[str]
    detail: Mapped[str]

Base.metadata.create_all(engine)
