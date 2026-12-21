from uuid import UUID
import hashlib

from fastapi import APIRouter, Depends, Query, Response

import rag_core
from .api_dependencies import get_stores, session_owner
from .conversations import ChatError
from .schemas import ConversationWrite

router = APIRouter()


@router.post("/sessions", status_code=201)
def create_session():
    store, _ = get_stores()
    return {"session_token": store.create_session()}


@router.post("/conversations", status_code=201)
def create_conversation(body: ConversationWrite, owner=Depends(session_owner)):
    store, _ = get_stores()
    return store.create(owner, body.title)


@router.get("/conversations")
def list_conversations(owner=Depends(session_owner), limit: int = Query(50, ge=1, le=100),
                       offset: int = Query(0, ge=0)):
    store, _ = get_stores()
    return {"conversations": store.list(owner, limit, offset)}


@router.get("/conversations/{conversation_id}")
def get_conversation(conversation_id: UUID, owner=Depends(session_owner),
                     limit: int = Query(100, ge=1, le=500), offset: int = Query(0, ge=0)):
    store, _ = get_stores()
    return store.get(owner, conversation_id.hex, limit, offset)


@router.patch("/conversations/{conversation_id}")
def rename_conversation(conversation_id: UUID, body: ConversationWrite, owner=Depends(session_owner)):
    store, _ = get_stores()
    store.rename(owner, conversation_id.hex, body.title)
    return {"id": conversation_id.hex, "title": body.title}


@router.delete("/conversations/{conversation_id}", status_code=204)
def delete_conversation(conversation_id: UUID, owner=Depends(session_owner)):
    store, _ = get_stores()
    store.delete(owner, conversation_id.hex)
    return Response(status_code=204)


@router.get("/sources/{chunk_id}")
def get_source(chunk_id: str, sha256: str | None = Query(default=None, pattern="^[0-9a-f]{64}$")):
    result = rag_core.ready_collection().get(ids=[chunk_id], include=["documents", "metadatas"])
    if not result["ids"]:
        raise ChatError(404, "Source not found in the current index.")
    if sha256 is not None and hashlib.sha256(result["documents"][0].encode("utf-8")).hexdigest() != sha256:
        raise ChatError(410, "This source has changed. Display the passage saved with the answer.")
    meta = result["metadatas"][0]
    return {"chunk_id": chunk_id, "doc_title": meta["doc_title"], "section": meta.get("section", ""),
            "text": result["documents"][0], "pages": meta.get("doc_pages") or None}


@router.get("/documents")
def list_documents(limit: int = Query(50, ge=1, le=100), offset: int = Query(0, ge=0)):
    result = rag_core.ready_collection().get(include=["metadatas"])
    documents = {}
    for meta in result["metadatas"]:
        title = meta["doc_title"]
        item = documents.setdefault(title, {"title": title, "chunks": 0})
        item["chunks"] += 1
    ordered = sorted(documents.values(), key=lambda d: d["title"])
    return {"documents": ordered[offset:offset + limit], "total": len(ordered)}
