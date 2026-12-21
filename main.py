from contextlib import asynccontextmanager
import logging
import time
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_serializer

import rag_core


@asynccontextmanager
async def lifespan(app):
    app.state.rag_ready = False
    try:
        rag_core.ready_collection()
        rag_core.get_model()
        app.state.rag_ready = True
    except Exception:
        logging.getLogger(__name__).warning("RAG unavailable; run setup checks and index before serving questions.")
    yield


app = FastAPI(title="Sokha-AI-backend", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware, allow_origins=rag_core.settings()["origins"],
    allow_credentials=False, allow_methods=["GET", "POST"], allow_headers=["Content-Type"],
)


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=4000, strict=True)
    k: int = Field(default=4, ge=1, le=10, strict=True)
    provider: Literal["gemini", "local"] = "gemini"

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

    @model_serializer(mode="wrap")
    def omit_missing_pages(self, handler):
        # Leave "pages" out when unknown, but keep other nulls such as timings.llm_seconds.
        data = handler(self)
        if data.get("pages") is None:
            data.pop("pages", None)
        return data


class Timings(BaseModel):
    # Demo only: how long each stage took. llm_seconds is None when the LLM was skipped.
    retrieval_seconds: float
    llm_seconds: float | None
    total_seconds: float


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]
    provider: Literal["gemini", "local"]
    timings: Timings


@app.get("/")
def read_root():
    return {"message": "Hello FastAPI"}


@app.get("/doc", include_in_schema=False)
def docs_redirect():
    return RedirectResponse(url="/docs")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ready")
def ready():
    if not getattr(app.state, "rag_ready", False):
        raise HTTPException(503, "RAG is not ready. Run setup and indexing, then restart the server.")
    try:
        rag_core.ready_collection()
    except Exception:
        raise HTTPException(503, "Index is unavailable or incomplete. Rebuild it and restart the server.") from None
    return {"status": "ready"}


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    if not getattr(app.state, "rag_ready", False):
        raise HTTPException(503, "RAG is not ready. Run setup and indexing, then restart the server.")
    started = time.perf_counter()
    timings = {}
    try:
        result = rag_core.ask(request.question, request.k, request.provider, timings)
    except rag_core.GenerationError as error:
        raise HTTPException(502, str(error)) from None
    except rag_core.RagError as error:
        raise HTTPException(503, str(error)) from None
    except ValueError as error:
        raise HTTPException(422, str(error)) from None
    except Exception:
        raise HTTPException(503, "Document search is temporarily unavailable.") from None
    timings.setdefault("retrieval_seconds", 0.0)
    timings.setdefault("llm_seconds", None)
    timings["total_seconds"] = round(time.perf_counter() - started, 3)
    return {**result, "provider": request.provider, "timings": timings}
