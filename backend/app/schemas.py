from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class TicketCreate(BaseModel):
    query: str = Field(min_length=5, max_length=4000)


class TicketReview(BaseModel):
    decision: Literal["approve", "edit", "reject", "escalate", "resolve"]
    text: str = Field("", max_length=6000)
    reviewer_id: str | None = Field(default=None, max_length=120)
    comments: str = Field("", max_length=2000)

    @model_validator(mode="after")
    def edited_text_required(self):
        if self.decision == "edit" and not self.text.strip():
            raise ValueError("Edited text is required")
        return self


class TicketUpdate(BaseModel):
    status: Literal["open", "escalated", "approved", "resolved"] | None = None
    category: str | None = Field(default=None, min_length=1, max_length=80)
    priority: Literal["Low", "Medium", "High", "Critical"] | None = None

    @model_validator(mode="after")
    def at_least_one_field(self):
        if not self.model_fields_set:
            raise ValueError("At least one field must be provided")
        if any(getattr(self, field) is None for field in self.model_fields_set):
            raise ValueError("Updated fields cannot be null")
        return self


class TicketResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    query: str
    status: str
    category: str
    priority: str
    analysis: dict
    final_response: str | None
    created_at: datetime
    updated_at: datetime | None = None


class DocumentResponse(BaseModel):
    id: int
    document: str
    title: str
    file_type: str
    uploaded_at: datetime
    version: int
    processing_status: str
    processing_error: str | None
    processing_error_type: str | None
    processing_stage: str | None
    processing_updated_at: datetime | None
    chunks: int
    status: str


class PageMetadata(BaseModel):
    page: int
    page_size: int
    total: int
    total_pages: int


class PaginatedTickets(BaseModel):
    items: list[TicketResponse]
    pagination: PageMetadata


class PaginatedDocuments(BaseModel):
    items: list[DocumentResponse]
    pagination: PageMetadata
