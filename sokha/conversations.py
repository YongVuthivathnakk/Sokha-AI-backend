from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import secrets
import sqlite3
import time
from uuid import uuid4


class ChatError(Exception):
    def __init__(self, status, detail):
        self.status, self.detail = status, detail


def now():
    return datetime.now(timezone.utc).isoformat()


class ConversationStore:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS sessions (
                    token_hash TEXT PRIMARY KEY, created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY, owner TEXT NOT NULL REFERENCES sessions(token_hash),
                    title TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS conversations_owner ON conversations(owner, updated_at);
                CREATE TABLE IF NOT EXISTS turns (
                    id TEXT PRIMARY KEY, conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                    request_id TEXT NOT NULL, question TEXT NOT NULL, options TEXT NOT NULL,
                    status TEXT NOT NULL, answer TEXT, error TEXT,
                    created_at TEXT NOT NULL, claimed_at REAL NOT NULL,
                    UNIQUE(conversation_id, request_id)
                );
                CREATE INDEX IF NOT EXISTS turns_conversation ON turns(conversation_id, created_at);
            """)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    def create_session(self):
        token = secrets.token_urlsafe(32)
        with self.connect() as db:
            db.execute("INSERT INTO sessions VALUES (?, ?)", (self.digest(token), now()))
        return token

    @staticmethod
    def digest(token):
        return hashlib.sha256(token.encode()).hexdigest()

    def owner(self, token):
        if not token or len(token) > 200:
            raise ChatError(401, "A valid X-Session-Token is required.")
        digest = self.digest(token)
        with self.connect() as db:
            if db.execute("SELECT 1 FROM sessions WHERE token_hash=?", (digest,)).fetchone() is None:
                raise ChatError(401, "A valid X-Session-Token is required.")
        return digest

    @staticmethod
    def require_conversation(db, owner, conversation_id):
        row = db.execute("SELECT * FROM conversations WHERE id=? AND owner=?", (conversation_id, owner)).fetchone()
        if row is None:
            raise ChatError(404, "Conversation not found.")
        return row

    def create(self, owner, title):
        conversation_id, timestamp = uuid4().hex, now()
        with self.connect() as db:
            db.execute("INSERT INTO conversations VALUES (?, ?, ?, ?, ?)",
                       (conversation_id, owner, title, timestamp, timestamp))
        return {"id": conversation_id, "title": title, "created_at": timestamp, "updated_at": timestamp}

    def list(self, owner, limit=50, offset=0):
        with self.connect() as db:
            return [dict(row) for row in db.execute(
                "SELECT id,title,created_at,updated_at FROM conversations WHERE owner=? "
                "ORDER BY updated_at DESC LIMIT ? OFFSET ?", (owner, limit, offset))]

    def get(self, owner, conversation_id, limit=100, offset=0):
        with self.connect() as db:
            result = dict(self.require_conversation(db, owner, conversation_id))
            result.pop("owner")
            result["total_messages"] = db.execute("SELECT COUNT(*) FROM turns WHERE conversation_id=?", (conversation_id,)).fetchone()[0]
            result["messages"] = [self.turn(row) for row in db.execute(
                "SELECT * FROM turns WHERE conversation_id=? ORDER BY created_at,id LIMIT ? OFFSET ?", (conversation_id, limit, offset))]
        return result

    @staticmethod
    def turn(row):
        return {"id": row["id"], "request_id": row["request_id"], "question": row["question"],
                "status": row["status"], "response": json.loads(row["answer"]) if row["answer"] else None,
                "error": row["error"], "created_at": row["created_at"]}

    def rename(self, owner, conversation_id, title):
        with self.connect() as db:
            self.require_conversation(db, owner, conversation_id)
            db.execute("UPDATE conversations SET title=?,updated_at=? WHERE id=?", (title, now(), conversation_id))

    def delete(self, owner, conversation_id):
        with self.connect() as db:
            self.require_conversation(db, owner, conversation_id)
            db.execute("DELETE FROM conversations WHERE id=?", (conversation_id,))

    def claim(self, owner, conversation_id, request_id, question, options):
        encoded = json.dumps(options, sort_keys=True)
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            self.require_conversation(db, owner, conversation_id)
            row = db.execute("SELECT * FROM turns WHERE conversation_id=? AND request_id=?",
                             (conversation_id, request_id)).fetchone()
            if row is not None:
                if row["question"] != question or row["options"] != encoded:
                    raise ChatError(409, "This request_id belongs to a different question or options.")
                if row["status"] == "completed":
                    return row["id"], json.loads(row["answer"]), None
                if row["status"] == "pending" and time.time() - row["claimed_at"] < 300:
                    raise ChatError(409, "This question is still being processed.")
            busy = db.execute("SELECT 1 FROM turns WHERE conversation_id=? AND status='pending' "
                              "AND claimed_at>? AND request_id<>?", (conversation_id, time.time() - 300, request_id)).fetchone()
            if busy:
                raise ChatError(409, "Wait for the current answer before sending another question.")
            turn_id = row["id"] if row else uuid4().hex
            claimed_at = time.time()
            if row is None:
                db.execute("INSERT INTO turns VALUES (?, ?, ?, ?, ?, 'pending', NULL, NULL, ?, ?)",
                           (turn_id, conversation_id, request_id, question, encoded, now(), claimed_at))
            else:
                db.execute("UPDATE turns SET status='pending',error=NULL,claimed_at=? WHERE id=?", (claimed_at, turn_id))
            db.execute("UPDATE conversations SET title=CASE WHEN title='New chat' THEN ? ELSE title END,"
                       "updated_at=? WHERE id=?", (question[:80], now(), conversation_id))
        return turn_id, None, claimed_at

    def history(self, owner, conversation_id):
        with self.connect() as db:
            self.require_conversation(db, owner, conversation_id)
            rows = db.execute("SELECT question,answer FROM turns WHERE conversation_id=? AND status='completed' "
                              "ORDER BY created_at DESC,id DESC LIMIT 3", (conversation_id,)).fetchall()
        return [{"question": r["question"][:1000], "answer": json.loads(r["answer"])["answer"][:1000],
                 "documents": [s["doc_title"] for s in json.loads(r["answer"])["sources"]][:4]}
                for r in reversed(rows)]

    def finish(self, turn_id, claimed_at, response=None, error=None):
        with self.connect() as db:
            updated = db.execute("UPDATE turns SET status=?,answer=?,error=? WHERE id=? AND claimed_at=? AND status='pending'",
                       ("completed" if response is not None else "failed",
                        json.dumps(response, ensure_ascii=False) if response is not None else None, error, turn_id, claimed_at))
            return updated.rowcount == 1
