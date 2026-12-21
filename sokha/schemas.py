from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_serializer
from uuid import UUID


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=4000, strict=True)
    k: int = Field(default=4, ge=1, le=10, strict=True)
    conversation_id: UUID | None = None
    request_id: UUID | None = None
    document_titles: list[str] | None = Field(default=None, min_length=1, max_length=5)
    provider: Literal["gemini", "local"] = "gemini"

    @field_validator("document_titles")
    @classmethod
    def valid_titles(cls, value):
        if value is not None and any(not title.strip() or len(title) > 250 for title in value):
            raise ValueError("Document titles must contain 1–250 characters.")
        return list(dict.fromkeys(title.strip() for title in value)) if value else value

    @field_validator("question", mode="before")
    @classmethod
    def nonempty(cls, value):
        if not isinstance(value, str):
            return value
        if not value.strip():
            raise ValueError("Question must not be empty.")
        return value.strip()


class Source(BaseModel):
    citation: int
    chunk_id: str
    doc_title: str
    section: str
    score: float
    text: str
    pages: str | None = None
    source_url: str | None = None


class Timings(BaseModel):
    # Demo only: how long each stage took. llm_seconds is None when the LLM was skipped.
    # retrieval_seconds = embedding_seconds + search_seconds (+ a little overhead).
    retrieval_seconds: float
    llm_seconds: float | None
    total_seconds: float
    embedding_seconds: float | None = None
    search_seconds: float | None = None
    filter_seconds: float | None = None

    @model_serializer(mode="wrap")
    def keep_llm_null(self, handler):
        # /ask drops None fields, but the frontend needs "llm_seconds": null.
        data = handler(self)
        data.setdefault("llm_seconds", self.llm_seconds)
        return data


class RetrievalStats(BaseModel):
    # Demo only: what the relevance filter did with the retrieved passages.
    candidates: int
    kept: int
    threshold: float
    top_score: float | None = None


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]
    conversation_id: str | None = None
    message_id: str | None = None
    provider: Literal["gemini", "local"] | None = None
    timings: Timings | None = None
    retrieval: RetrievalStats | None = None


class ConversationWrite(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str = Field(default="New chat", min_length=1, max_length=120, strict=True)

    @field_validator("title")
    @classmethod
    def nonempty_title(cls, value):
        if not value.strip():
            raise ValueError("Title must not be blank.")
        return value.strip()


class DocumentWrite(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str = Field(min_length=1, max_length=250, strict=True)
    text: str = Field(min_length=1, max_length=200000, strict=True)
    section: str = Field(default="", max_length=250, strict=True)

    @field_validator("title", "text")
    @classmethod
    def nonempty_text(cls, value):
        if not value.strip() or "\x00" in value:
            raise ValueError("Text must be nonempty and contain no null characters.")
        return value.strip()

