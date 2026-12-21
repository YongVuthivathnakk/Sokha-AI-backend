import argparse
import json
import sys
import time
from functools import lru_cache
from pathlib import Path
from threading import Lock

from sokha.data import data_snapshot as read_snapshot, metadata
from sokha.retrieval import search, validate_question
from sokha.config import load_settings
from sokha.embeddings import load_model
from sokha.errors import RagError, GenerationError
from sokha.indexing import active_collection, build_index, rollback_index
from sokha import generation
from sokha.chat import greeting, followup_query
from sokha.generation import PROVIDERS, SYSTEM_RULES, answer_language, build_prompt, no_answer, normalize_citations, source

ROOT = Path(__file__).resolve().parent
MODEL_LOCK = Lock()
ENCODE_LOCK = Lock()


@lru_cache(maxsize=1)
def settings():
    return load_settings(ROOT)


@lru_cache(maxsize=1)
def _load_model():
    return load_model(settings()["model"])


def get_model():
    with MODEL_LOCK:
        return _load_model()


@lru_cache(maxsize=1)
def get_client():
    import chromadb

    return chromadb.PersistentClient(path=settings()["db"])


def data_snapshot():
    return read_snapshot(ROOT)


def encode(texts, query=False):
    if settings()["model"].startswith("intfloat/"):
        prefix = "query: " if query else "passage: "
        texts = [prefix + text for text in texts]
    model = get_model()
    with ENCODE_LOCK:
        return model.encode(
            texts, normalize_embeddings=True,
            batch_size=settings().get("embedding_batch_size", 8),
        ).tolist()


def index():
    rows, fingerprint = data_snapshot()
    config = settings()
    app_db = config.get("app_db", str(ROOT / "runtime" / "sokha.sqlite3"))
    if Path(app_db).is_file():
        from sokha.api_dependencies import stores
        from sokha.documents import publish_import
        _, documents = stores(app_db)
        if documents.snapshot():
            return publish_import(rows, config, documents, sys.modules[__name__])
    return build_index(rows, fingerprint, settings(), get_client(), encode, metadata)


def ready_collection():
    return active_collection(get_client(), settings()["collection"])


def retrieve(question: str, k: int = 4, document_titles=None, timings=None):
    question = validate_question(question, k)
    return search(question, k, ready_collection(), encode, document_titles, timings)


def generate(question, hits, history=None, provider="gemini"):
    return generation.generate(question, hits, settings(), history, provider)


def ask(question: str, k: int = 4, history=None, document_titles=None,
        provider: str = "gemini", timings: dict | None = None, stats: dict | None = None):
    """Answers a question. Pass dicts to receive how each IR stage went (for the demo):
    `timings`: embedding_seconds, search_seconds, retrieval_seconds (both together),
    filter_seconds and llm_seconds (None when the LLM was skipped: greeting, or no passage
    passed MIN_SCORE). `stats`: candidates (passages retrieved), kept (passed MIN_SCORE),
    threshold and top_score."""
    question = validate_question(question, k)
    if provider not in PROVIDERS:
        raise ValueError("provider must be 'gemini' or 'local'.")
    timings = {} if timings is None else timings
    stats = {} if stats is None else stats
    timings["retrieval_seconds"] = 0.0
    timings["llm_seconds"] = None
    welcome = greeting(question)
    if welcome is not None:
        return welcome
    query = followup_query(question, history)
    started = time.perf_counter()
    results = (retrieve(query, k, document_titles, timings=timings) if document_titles
               else retrieve(query, k, timings=timings))
    timings["retrieval_seconds"] = round(time.perf_counter() - started, 3)
    started = time.perf_counter()
    threshold = settings()["threshold"]
    hits = [hit for hit in results if hit["score"] >= threshold]
    timings["filter_seconds"] = round(time.perf_counter() - started, 4)
    stats.update(candidates=len(results), kept=len(hits), threshold=threshold,
                 top_score=round(max(hit["score"] for hit in results), 3) if results else None)
    if not hits:
        return no_answer(question)
    started = time.perf_counter()
    try:
        return generate(question, hits, history, provider)
    finally:
        timings["llm_seconds"] = round(time.perf_counter() - started, 3)


def main():
    parser = argparse.ArgumentParser(description="Sokha AI document search and answers")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("index")
    commands.add_parser("rollback")
    for command in ("retrieve", "ask"):
        sub = commands.add_parser(command)
        sub.add_argument("question")
        sub.add_argument("-k", type=int, default=4)
        if command == "retrieve":
            sub.add_argument("--html", action="store_true", help="Save a readable Khmer browser preview")
        else:
            sub.add_argument("--provider", choices=PROVIDERS, default="gemini")
    args = parser.parse_args()
    try:
        settings()
        if args.command == "index":
            index()
        elif args.command == "rollback":
            rollback_index(settings(), get_client())
        else:
            result = (retrieve(args.question, args.k) if args.command == "retrieve"
                      else ask(args.question, args.k, provider=args.provider))
            if args.command == "retrieve" and args.html:
                from retrieval_preview import write_preview

                output = write_preview(args.question, result, ROOT / "outputs" / "khmer_retrieval.html")
                print(f"Open in your browser: {output}")
            else:
                print(json.dumps(result, ensure_ascii=False, indent=2))
    except (RagError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except Exception:
        print("Error: RAG operation failed. Check dependencies, model download, and database access.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
