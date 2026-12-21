from pathlib import PurePath
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from starlette.concurrency import run_in_threadpool

import rag_core
from .api_dependencies import get_stores, require_admin
from .documents import publish
from .schemas import DocumentWrite
from .conversations import ChatError

router = APIRouter(prefix="/admin/documents", dependencies=[Depends(require_admin)])


@router.get("")
def list_managed_documents(limit: int = Query(50, ge=1, le=100), offset: int = Query(0, ge=0)):
    _, documents = get_stores()
    return {"documents": documents.list(limit, offset)}


@router.post("", status_code=201)
def create_document(body: DocumentWrite):
    _, documents = get_stores()
    return documents.save(body)


@router.post("/upload", status_code=201)
async def upload_document(request: Request, title: str = Query(min_length=1, max_length=250),
                          filename: str = Query(min_length=1, max_length=250)):
    if PurePath(filename).suffix.lower() not in {".txt", ".md"}:
        raise HTTPException(415, "Upload UTF-8 .txt or .md files. PDF and Word extraction are not supported yet.")
    content = bytearray()
    async for part in request.stream():
        if len(content) + len(part) > 800000:
            raise HTTPException(413, "The text upload exceeds 800 KB.")
        content.extend(part)
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise HTTPException(422, "The file must contain UTF-8 text.") from None
    from pydantic import ValidationError
    try:
        body = DocumentWrite(title=title, text=text)
    except ValidationError:
        raise HTTPException(422, "Provide a nonempty title and 1–200000 characters of text.") from None
    return await run_in_threadpool(create_document, body)


@router.post("/publish")
def publish_documents():
    _, documents = get_stores()
    try:
        result = publish(documents, rag_core)
    except rag_core.RagError as error:
        raise HTTPException(503, str(error)) from None
    except ChatError:
        raise
    except Exception:
        raise HTTPException(503, "Document indexing is unavailable. The previous index is preserved; retry publishing.") from None
    return result


@router.get("/{document_id}")
def get_document(document_id: UUID):
    _, documents = get_stores()
    return documents.get(document_id.hex)


@router.put("/{document_id}")
def replace_document(document_id: UUID, body: DocumentWrite):
    _, documents = get_stores()
    documents.get(document_id.hex)
    return documents.save(body, document_id.hex)


@router.delete("/{document_id}", status_code=202)
def delete_document(document_id: UUID):
    _, documents = get_stores()
    documents.delete(document_id.hex)
    return {"id": document_id.hex, "status": "delete_pending"}
