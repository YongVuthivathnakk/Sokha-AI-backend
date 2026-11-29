import hashlib
from pathlib import Path
from uuid import uuid4

from filelock import FileLock, Timeout

from .errors import RagError


def active_collection(client, name):
    from chromadb.errors import NotFoundError

    try:
        registry = client.get_collection(name + "_registry", embedding_function=None)
    except NotFoundError:
        active = name
    else:
        active = (registry.metadata or {}).get("active", name)
    try:
        collection = client.get_collection(active, embedding_function=None)
    except NotFoundError:
        raise RagError("Index is missing. Run python rag_core.py index.") from None
    fingerprint = (collection.metadata or {}).get("data_sha256")
    if not fingerprint or fingerprint == "indexing" or collection.count() == 0:
        raise RagError("Index is incomplete. Run python rag_core.py index.")
    return collection


def build_index(rows, fingerprint, config, client, encode, metadata):
    directory = Path(config["db"])
    directory.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(str(directory / (config["collection"] + ".index.lock")), timeout=0):
            return _build(rows, fingerprint, config, client, encode, metadata)
    except Timeout:
        raise RagError("Another indexing process is running. Try again after it finishes.") from None


def _build(rows, fingerprint, config, client, encode, metadata):
    name = config["collection"]
    try:
        previous = active_collection(client, name)
    except RagError:
        previous = None
    if (previous is not None and previous.count() == len(rows)
            and (previous.metadata or {}).get("data_sha256") == fingerprint):
        print(f"Index unchanged: {len(rows)} chunks")
        return len(rows)

    replacement = client.create_collection(
        name + "_" + uuid4().hex, embedding_function=None,
        metadata={"data_sha256": "indexing", "model": config["model"]},
        configuration={"hnsw": {"space": "cosine"}},
    )
    for start in range(0, len(rows), 32):
        batch = rows[start:start + 32]
        ids = [row["chunk_id"] for row in batch]
        texts = [f"{r['doc_title']} | {r.get('section', '')}\n{r['text']}" for r in batch]
        hashes = [hashlib.sha256(text.encode("utf-8")).hexdigest() for text in texts]
        reusable = {}
        if previous is not None:
            stored = previous.get(ids=ids, include=["embeddings", "metadatas"])
            for chunk_id, vector, meta in zip(stored["ids"], stored["embeddings"], stored["metadatas"]):
                reusable[chunk_id] = (vector.tolist(), (meta or {}).get("embedding_sha256"))
        vectors = [
            reusable[cid][0] if cid in reusable and reusable[cid][1] == digest else None
            for cid, digest in zip(ids, hashes)
        ]
        missing = [i for i, vector in enumerate(vectors) if vector is None]
        if missing:
            encoded = encode([texts[i] for i in missing])
            for i, vector in zip(missing, encoded):
                vectors[i] = vector
        replacement.upsert(
            ids=ids, embeddings=vectors, documents=[r["text"] for r in batch],
            metadatas=[{**metadata(r), "embedding_sha256": h} for r, h in zip(batch, hashes)],
        )
    if replacement.count() != len(rows):
        raise RagError("Index count does not match the dataset. Run index again.")
    replacement.modify(metadata={"data_sha256": fingerprint, "model": config["model"]})
    registry = client.get_or_create_collection(name + "_registry", embedding_function=None)
    pointer = {"active": replacement.name}
    if previous is not None:
        pointer["previous"] = previous.name
    registry.modify(metadata=pointer)
    print(f"Indexed {len(rows)} chunks")
    return len(rows)


def rollback_index(config, client):
    from chromadb.errors import NotFoundError

    directory = Path(config["db"])
    directory.mkdir(parents=True, exist_ok=True)
    with FileLock(str(directory / (config["collection"] + ".index.lock")), timeout=0):
        try:
            registry = client.get_collection(config["collection"] + "_registry", embedding_function=None)
        except NotFoundError:
            raise RagError("No previous index is available.") from None
        pointer = registry.metadata or {}
        previous = pointer.get("previous")
        if not previous:
            raise RagError("No previous index is available.")
        collection = client.get_collection(previous, embedding_function=None)
        if collection.count() == 0 or (collection.metadata or {}).get("data_sha256") in (None, "indexing"):
            raise RagError("Previous index is incomplete; rollback stopped.")
        registry.modify(metadata={"active": previous, "previous": pointer["active"]})
    print("Restored previous index")
