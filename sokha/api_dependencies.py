from functools import lru_cache
import os
from pathlib import Path
import secrets

from fastapi import Header, HTTPException

import rag_core
from .conversations import ConversationStore
from .documents import DocumentStore


@lru_cache(maxsize=4)
def stores(path):
    chat = ConversationStore(path)
    return chat, DocumentStore(chat)


def get_stores():
    config = rag_core.settings()
    return stores(config.get("app_db", str(rag_core.ROOT / "runtime" / "sokha.sqlite3")))


def require_admin(x_admin_key: str | None = Header(default=None)):
    expected = os.getenv("ADMIN_API_KEY", "").strip()
    if not expected:
        raise HTTPException(503, "Document administration is disabled. Configure ADMIN_API_KEY.")
    if not x_admin_key or not secrets.compare_digest(x_admin_key.encode(), expected.encode()):
        raise HTTPException(401, "A valid X-Admin-Key is required.")


def session_owner(x_session_token: str | None = Header(default=None)):
    store, _ = get_stores()
    return store.owner(x_session_token)
