from contextlib import asynccontextmanager
import logging
import sqlite3
from threading import BoundedSemaphore
from time import perf_counter
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Header, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse, JSONResponse
from fastapi.exceptions import RequestValidationError
from sokha.schemas import AskRequest, AskResponse
from sokha.generation import client_session
from sokha.chat import greeting
from sokha.api_dependencies import get_stores
from sokha.conversations import ChatError
from sokha.features_api import router as features_router
from sokha.document_api import router as document_router

import rag_core


@asynccontextmanager
async def lifespan(app):
    app.state.rag_ready = False
    app.state.ask_slots = BoundedSemaphore(rag_core.settings().get("max_concurrent_requests", 4))
    try:
        rag_core.ready_collection()
        rag_core.get_model()
        # The first encode on a GPU (Apple MPS) is slow (~0.6 s); do it now, not on the first question.
        rag_core.encode(["warm up"], query=True)
        app.state.rag_ready = True
    except rag_core.RagError as error:
        logging.getLogger(__name__).warning("RAG unavailable: %s", error)
    except Exception:
        logging.getLogger(__name__).warning("RAG unavailable; run setup checks and index before serving questions.")
    with client_session():
        yield
    app.state.rag_ready = False


app = FastAPI(title="Sokha-AI-backend", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware, allow_origins=rag_core.settings()["origins"],
    allow_credentials=False, allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
    allow_headers=["Content-Type", "X-Session-Token", "X-Admin-Key"],
    expose_headers=["X-Request-ID", "Retry-After"],
)
app.include_router(features_router)
app.include_router(document_router)


@app.exception_handler(HTTPException)
async def http_error(request: Request, error: HTTPException):
    retryable = error.status_code in {429, 502, 503, 504}
    code = {401: "authentication_required", 404: "not_found", 409: "request_conflict",
            422: "invalid_request", 502: "provider_error", 503: "temporarily_unavailable"}.get(error.status_code, "request_failed")
    result = {"detail": error.detail, "code": getattr(request.state, "error_code", code),
              "retryable": getattr(request.state, "retryable", retryable)}
    for key in ("conversation_id", "message_id", "chat_request_id"):
        value = getattr(request.state, key, None)
        if value is not None:
            result[key] = value
    return JSONResponse(status_code=error.status_code, content=result, headers=error.headers)


@app.exception_handler(ChatError)
async def chat_error(request: Request, error: ChatError):
    return await http_error(request, HTTPException(error.status, error.detail))


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, error: RequestValidationError):
    details = [{"loc": list(item["loc"]), "msg": item["msg"], "type": item["type"]} for item in error.errors()]
    return JSONResponse(status_code=422, content={"detail": details, "code": "invalid_request", "retryable": False})


@app.exception_handler(rag_core.RagError)
async def retrieval_error(request: Request, error: rag_core.RagError):
    return await http_error(request, HTTPException(503, str(error)))


@app.exception_handler(sqlite3.Error)
async def storage_error(request: Request, error: sqlite3.Error):
    return await http_error(request, HTTPException(503, "Storage is temporarily unavailable. Please retry."))


@app.middleware("http")
async def request_diagnostics(request, call_next):
    request_id = uuid4().hex
    started = perf_counter()
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    logging.getLogger(__name__).info(
        "request=%s method=%s status=%s duration_ms=%.1f",
        request_id, request.method, response.status_code, (perf_counter() - started) * 1000,
    )
    return response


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


@app.post("/ask", response_model=AskResponse, response_model_exclude_none=True)
def ask(request: AskRequest, http_request: Request, x_session_token: str | None = Header(default=None)):
    store = turn_id = claimed_at = None
    history = []
    started = perf_counter()
    timings = {"retrieval_seconds": 0.0, "llm_seconds": None}
    stats = {}
    if request.request_id is not None and request.conversation_id is None:
        raise HTTPException(422, "request_id requires a conversation_id.")
    if request.conversation_id is not None:
        store, _ = get_stores()
        owner = store.owner(x_session_token)
        conversation_id = request.conversation_id.hex
        request_id = (request.request_id or uuid4()).hex
        turn_id, cached, claimed_at = store.claim(owner, conversation_id, request_id, request.question,
                                                {"k": request.k, "document_titles": request.document_titles,
                                                 "provider": request.provider})
        http_request.state.conversation_id = conversation_id
        http_request.state.message_id = turn_id
        http_request.state.chat_request_id = request_id
        if cached is not None:
            return cached
    slots = None
    try:
        if store is not None:
            history = store.history(owner, conversation_id)
        result = greeting(request.question)
        if result is None:
            if not getattr(app.state, "rag_ready", False):
                raise HTTPException(503, "RAG is not ready. Run setup and indexing, then restart the server.")
            slots = app.state.ask_slots
            if not slots.acquire(blocking=False):
                slots = None
                raise HTTPException(503, "The assistant is busy. Please retry shortly.", headers={"Retry-After": "2"})
            result = rag_core.ask(request.question, request.k, history=history,
                                  document_titles=request.document_titles,
                                  provider=request.provider, timings=timings, stats=stats)
        timings["total_seconds"] = round(perf_counter() - started, 3)
        result = {**result, "provider": request.provider, "timings": timings,
                  **({"retrieval": stats} if stats else {})}
        if store is not None:
            result = {**result, "conversation_id": conversation_id, "message_id": turn_id}
            if not store.finish(turn_id, claimed_at, response=result):
                raise HTTPException(409, "This question was superseded or the conversation was deleted. Reload the conversation.")
        return result
    except HTTPException as error:
        if store is not None:
            store.finish(turn_id, claimed_at, error="Please retry this question.")
        raise
    except rag_core.GenerationError as error:
        if store is not None:
            store.finish(turn_id, claimed_at, error=str(error))
        http_request.state.error_code = error.code
        http_request.state.retryable = error.retryable
        raise HTTPException(502, str(error)) from None
    except rag_core.RagError as error:
        if store is not None:
            store.finish(turn_id, claimed_at, error=str(error))
        raise HTTPException(503, str(error)) from None
    except ValueError as error:
        if store is not None:
            store.finish(turn_id, claimed_at, error="Invalid question or answer format.")
        raise HTTPException(422, str(error)) from None
    except Exception:
        if store is not None:
            store.finish(turn_id, claimed_at, error="The assistant is temporarily unavailable. Please retry.")
        logging.getLogger(__name__).error("Document search failed unexpectedly.")
        raise HTTPException(503, "Document search is temporarily unavailable.") from None
    finally:
        if slots is not None:
            slots.release()
