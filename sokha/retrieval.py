import logging
from time import perf_counter


def validate_question(question, k):
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must not be empty.")
    if len(question.strip()) > 4000:
        raise ValueError("Question must be at most 4000 characters.")
    if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= 10:
        raise ValueError("k must be an integer between 1 and 10.")
    return question.strip()


def search(question, k, collection, encode, document_titles=None, timings=None):
    """Dense retrieval: embed the query, then find the k nearest passages (cosine, HNSW).
    Pass a dict as `timings` to receive embedding_seconds and search_seconds."""
    filters = {"where": {"doc_title": {"$in": document_titles}}} if document_titles else {}
    started = perf_counter()
    vectors = encode([question], query=True)
    embedded = perf_counter()
    result = collection.query(
        query_embeddings=vectors, n_results=min(k, collection.count()),
        include=["documents", "metadatas", "distances"],
        **filters,
    )
    searched = perf_counter()
    logging.getLogger(__name__).debug(
        "embedding_ms=%.1f search_ms=%.1f", (embedded - started) * 1000, (searched - embedded) * 1000,
    )
    if timings is not None:
        timings["embedding_seconds"] = round(embedded - started, 4)
        timings["search_seconds"] = round(searched - embedded, 4)
    return [
        {"id": chunk_id, "text": text, "meta": meta, "score": float(1 - distance)}
        for chunk_id, text, meta, distance in zip(
            result["ids"][0], result["documents"][0],
            result["metadatas"][0], result["distances"][0],
        )
    ]
