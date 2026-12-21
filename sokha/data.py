import hashlib
import json

from .errors import RagError


def data_snapshot(root):
    try:
        content = (root / "data" / "data.jsonl").read_bytes()
        rows = [json.loads(line) for line in content.decode("utf-8-sig").splitlines() if line.strip()]
    except (OSError, UnicodeError, json.JSONDecodeError):
        raise RagError("Cannot load data/data.jsonl; run python check_setup.py.") from None
    seen = set()
    for row in rows:
        if not isinstance(row, dict) or not all(
            isinstance(row.get(key), str) and row[key].strip()
            for key in ("chunk_id", "doc_title", "text")
        ):
            raise RagError("Every data chunk needs a nonempty chunk_id, doc_title, and text.")
        if row["chunk_id"] in seen:
            raise RagError("Duplicate chunk_id in data/data.jsonl.")
        seen.add(row["chunk_id"])
    if not rows:
        raise RagError("data/data.jsonl has no chunks.")
    return rows, hashlib.sha256(content).hexdigest()


def metadata(row):
    return {
        key: ", ".join(map(str, value)) if isinstance(value, list) else value
        for key, value in row.items()
        if key not in {"text", "image_path"} and value is not None
        and isinstance(value, (str, int, float, bool, list))
    }
