import hashlib
import json
from uuid import uuid4

from .conversations import ChatError, now


class DocumentStore:
    def __init__(self, store):
        self.store = store
        with store.connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS documents (
                id TEXT PRIMARY KEY, title TEXT NOT NULL, text TEXT NOT NULL,
                section TEXT NOT NULL, revision INTEGER NOT NULL,
                status TEXT NOT NULL, updated_at TEXT NOT NULL, error TEXT
            )""")

    def list(self, limit=50, offset=0):
        with self.store.connect() as db:
            return [dict(r) for r in db.execute(
                "SELECT id,title,section,revision,status,updated_at,error FROM documents "
                "ORDER BY updated_at DESC LIMIT ? OFFSET ?", (limit, offset))]

    def get(self, document_id):
        with self.store.connect() as db:
            row = db.execute("SELECT * FROM documents WHERE id=?", (document_id,)).fetchone()
        if row is None:
            raise ChatError(404, "Document not found.")
        return dict(row)

    def save(self, document, document_id=None):
        document_id = document_id or uuid4().hex
        with self.store.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            old = db.execute("SELECT revision FROM documents WHERE id=?", (document_id,)).fetchone()
            revision = old["revision"] + 1 if old else 1
            db.execute("INSERT INTO documents VALUES (?, ?, ?, ?, ?, 'pending', ?, NULL) "
                       "ON CONFLICT(id) DO UPDATE SET title=excluded.title,text=excluded.text,"
                       "section=excluded.section,revision=excluded.revision,status='pending',"
                       "updated_at=excluded.updated_at,error=NULL",
                       (document_id, document.title, document.text, document.section, revision, now()))
        return self.get(document_id)

    def delete(self, document_id):
        with self.store.connect() as db:
            result = db.execute("UPDATE documents SET status='delete_pending',revision=revision+1,"
                                "updated_at=?,error=NULL WHERE id=?", (now(), document_id))
            if result.rowcount == 0:
                raise ChatError(404, "Document not found.")

    def snapshot(self):
        with self.store.connect() as db:
            return [dict(r) for r in db.execute("SELECT * FROM documents ORDER BY id")]

    def mark(self, documents, error=None):
        with self.store.connect() as db:
            for document in documents:
                if error:
                    db.execute("UPDATE documents SET error=? WHERE id=? AND revision=?",
                               (error, document["id"], document["revision"]))
                    continue
                status = "deleted" if document["status"] in {"deleted", "delete_pending"} else "indexed"
                db.execute("UPDATE documents SET status=?,error=? WHERE id=? AND revision=?",
                           ("failed" if error else status, error, document["id"], document["revision"]))


def chunk_document(document):
    text = document["text"].replace("\r\n", "\n")
    return [{"chunk_id": f"managed_{document['id']}_{i // 900:04d}",
             "doc_title": document["title"], "section": document["section"],
             "text": text[i:i + 1000], "managed_document_id": document["id"],
             "document_revision": document["revision"]}
            for i in range(0, len(text), 900)]


def rows_fingerprint(rows):
    return hashlib.sha256(json.dumps(sorted(rows, key=lambda r: r["chunk_id"]),
                                     ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def publish_import(rows, config, store, core):
    from filelock import FileLock, Timeout

    try:
        with FileLock(str(store.store.path) + ".publish.lock", timeout=0):
            documents = store.snapshot()
            for document in documents:
                if document["status"] not in {"delete_pending", "deleted"}:
                    rows.extend(chunk_document(document))
            count = core.build_index(rows, rows_fingerprint(rows), config, core.get_client(), core.encode, core.metadata)
            store.mark(documents)
            return count
    except Timeout:
        raise core.RagError("Another document publish is running.") from None


def publish(store, core):
    from filelock import FileLock, Timeout

    config = core.settings()
    documents = []
    try:
        with FileLock(str(store.store.path) + ".publish.lock", timeout=0):
            documents = store.snapshot()
            try:
                collection = core.ready_collection()
            except core.RagError:
                try:
                    rows, _ = core.data_snapshot()
                except core.RagError:
                    rows = []
            else:
                stored = collection.get(include=["documents", "metadatas"])
                rows = [{**{k: v for k, v in meta.items() if k != "embedding_sha256"}, "chunk_id": cid, "text": text}
                        for cid, text, meta in zip(stored["ids"], stored["documents"], stored["metadatas"])
                        if not (meta or {}).get("managed_document_id")]
            for document in documents:
                if document["status"] not in {"delete_pending", "deleted"}:
                    rows.extend(chunk_document(document))
            if not rows:
                raise ChatError(409, "Publishing would leave the knowledge base empty.")
            fingerprint = rows_fingerprint(rows)
            count = core.build_index(rows, fingerprint, config, core.get_client(), core.encode, core.metadata)
            store.mark(documents)
            return {"status": "indexed", "chunks": count, "documents": len(documents)}
    except Timeout:
        raise ChatError(409, "Another document publish is running.") from None
    except ChatError:
        raise
    except Exception:
        store.mark(documents, "Indexing failed. The previous index remains available; retry publishing.")
        raise
