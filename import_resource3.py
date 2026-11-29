import hashlib
import json
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parent


def import_sections():
    source = ROOT / "data" / "resource3_text"
    dataset = ROOT / "data" / "data.jsonl"
    files = sorted(source.glob("*.txt"))
    if not files:
        raise ValueError("No TXT sections found in data/resource3_text.")

    original = dataset.read_bytes()
    rows = [json.loads(line) for line in original.decode("utf-8-sig").splitlines() if line.strip()]
    records = {row["chunk_id"]: row for row in rows}
    if len(records) != len(rows):
        raise ValueError("Existing dataset has duplicate chunk IDs; import stopped.")

    manifest_path = ROOT / "data" / "resource3_manifest.json"
    provenance = {}
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for document in manifest["documents"]:
            for section in document["sections"]:
                if section["file"] in provenance:
                    raise ValueError("Duplicate section filename in resource3_manifest.json.")
                provenance[section["file"]] = {
                    "source_file": document["source_file"],
                    "source_sha256": document["source_sha256"],
                    "prepared_sha256": section["sha256"],
                }
        missing = sorted(set(provenance) - {path.name for path in files})
        if missing:
            raise ValueError(f"Missing prepared sections listed in resource3_manifest.json: {', '.join(missing)}")

    added = updated = 0
    for path in files:
        content = path.read_bytes()
        text = content.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n").strip()
        if not text or "\ufffd" in text:
            raise ValueError(f"Empty or damaged text: {path.name}")
        origin = provenance.get(path.name, {})
        if origin and hashlib.sha256(content).hexdigest() != origin["prepared_sha256"]:
            raise ValueError(f"Prepared section changed; review extraction manifest: {path.name}")
        title, separator, section = path.stem.rpartition("--")
        if not separator or not title or not section:
            raise ValueError(f"Expected Document--Section.txt filename: {path.name}")
        chunk_id = "resource3_" + hashlib.sha256(path.name.encode("utf-8")).hexdigest()[:20]
        row = {
            "chunk_id": chunk_id, "doc_title": title, "author": "", "publisher": "",
            "language": "km" if any("\u1780" <= char <= "\u17ff" for char in text) else "en",
            "chunk_type": "text", "pdf_pages": [], "doc_pages": [],
            "section": section, "text": text, "image_path": None,
            "prepared_file": f"resource3_text/{path.name}",
            **{key: value for key, value in origin.items() if key != "prepared_sha256"},
        }
        added += chunk_id not in records
        updated += chunk_id in records and records[chunk_id] != row
        records[chunk_id] = row

    if added or updated:
        backup_dir = ROOT / "outputs" / "resource3-ingestion"
        backup_dir.mkdir(parents=True, exist_ok=True)
        backup = backup_dir / f"data-before-{hashlib.sha256(original).hexdigest()[:16]}.jsonl"
        if not backup.exists():
            backup.write_bytes(original)
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=dataset.parent, suffix=".tmp", delete=False
        ) as stream:
            temporary = Path(stream.name)
            for row in records.values():
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        try:
            temporary.replace(dataset)
        finally:
            temporary.unlink(missing_ok=True)

    print(f"Added {added}; updated {updated}; total {len(records)} chunks.")
    return len(records)


if __name__ == "__main__":
    try:
        import_sections()
    except (OSError, UnicodeError, ValueError, KeyError) as error:
        raise SystemExit(f"Import failed: {error}") from None
