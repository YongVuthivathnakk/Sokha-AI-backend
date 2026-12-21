import hashlib
import math
import os

from .errors import RagError


def positive_integer(name, default, maximum):
    try:
        value = int(os.getenv(name, str(default)))
    except ValueError:
        raise RagError(f"{name} must be an integer between 1 and {maximum}.") from None
    if not 1 <= value <= maximum:
        raise RagError(f"{name} must be an integer between 1 and {maximum}.")
    return value


def load_settings(root):
    from dotenv import load_dotenv

    load_dotenv(root / ".env", override=False)
    model = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3").strip()
    if model not in {"BAAI/bge-m3", "intfloat/multilingual-e5-base"}:
        raise RagError("EMBEDDING_MODEL must be BAAI/bge-m3 or intfloat/multilingual-e5-base.")
    try:
        threshold = float(os.getenv("MIN_SCORE", "0.45"))
    except ValueError:
        raise RagError("MIN_SCORE must be a number between -1 and 1.") from None
    if not math.isfinite(threshold) or not -1 <= threshold <= 1:
        raise RagError("MIN_SCORE must be a number between -1 and 1.")
    gemini_model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
    if not gemini_model:
        raise RagError("GEMINI_MODEL must not be empty.")
    return {
        "model": model,
        "threshold": threshold,
        "db": str(root / os.getenv("CHROMA_PATH", "chroma_db")),
        "app_db": str(root / os.getenv("APP_DB_PATH", "runtime/sokha.sqlite3")),
        "collection": "sokha_" + hashlib.sha256((model + ":v1").encode()).hexdigest()[:16],
        "gemini_model": gemini_model,
        "local_model": os.getenv("LOCAL_MODEL", "qwen2.5:7b").strip(),
        "local_url": os.getenv("LOCAL_LLM_URL", "http://localhost:11434").strip().rstrip("/"),
        "max_concurrent_requests": positive_integer("MAX_CONCURRENT_REQUESTS", 4, 64),
        "gemini_timeout_ms": positive_integer("GEMINI_TIMEOUT_MS", 30000, 120000),
        "embedding_batch_size": positive_integer("EMBEDDING_BATCH_SIZE", 8, 128),
        "origins": [s.strip() for s in os.getenv(
            "CORS_ORIGINS", "http://localhost:3000,http://localhost:5173"
        ).split(",") if s.strip()],
    }
