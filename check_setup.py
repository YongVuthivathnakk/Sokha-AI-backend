import importlib.metadata
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PACKAGES = (
    "fastapi", "uvicorn", "sentence-transformers", "huggingface-hub", "chromadb",
    "google-genai", "python-dotenv",
)
FIELDS = {
    "chunk_id", "doc_title", "author", "publisher", "language",
    "chunk_type", "pdf_pages", "doc_pages", "section", "text", "image_path",
}


def main():
    failures = []

    def check(condition, message):
        print(f"[{'OK' if condition else 'FAIL'}] {message}")
        if not condition:
            failures.append(message)

    check(sys.prefix != sys.base_prefix, "Using a virtual environment")
    for package in PACKAGES:
        try:
            version = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            check(False, f"{package} is missing")
        else:
            check(True, f"{package} {version}")

    for module in ("numpy", "chromadb", "sentence_transformers", "google.genai", "dotenv"):
        try:
            result = subprocess.run(
                [sys.executable, "-c", f"import importlib; importlib.import_module({module!r})"],
                cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=180,
            )
        except subprocess.TimeoutExpired:
            check(False, f"{module}: runtime import timed out")
            continue
        if result.returncode == 0:
            check(True, f"{module} imports successfully")
        else:
            reason = "Windows Application Control blocked a native library" if (
                "Application Control" in result.stderr
            ) else "runtime import failed"
            check(False, f"{module}: {reason}")

    check((ROOT / ".env").is_file(), ".env exists (contents are not inspected)")
    example = ROOT / ".env.example"
    settings = example.read_text(encoding="utf-8-sig") if example.is_file() else ""
    names = {line.split("=", 1)[0].strip() for line in settings.splitlines()
             if "=" in line and not line.lstrip().startswith("#")}
    check("GEMINI_API_KEY" in names, ".env.example declares GEMINI_API_KEY")
    print("[NOTE] API key presence and validity have not been verified.")

    try:
        tracked = subprocess.run(
            ["git", "ls-files", "--", ".env"], cwd=ROOT,
            capture_output=True, text=True, check=True,
        )
        check(not tracked.stdout.strip(), ".env is not tracked by Git")
        for path in (".env", ".venv/", "chroma_db/"):
            ignored = subprocess.run(
                ["git", "check-ignore", "--", path], cwd=ROOT,
                capture_output=True, text=True,
            )
            check(ignored.returncode == 0, f"Git ignores {path}")
    except (OSError, subprocess.CalledProcessError):
        check(False, "Git safety checks could not run")

    rows = []
    try:
        data = (ROOT / "data" / "data.jsonl").read_text(encoding="utf-8-sig")
        for line_number, line in enumerate(data.splitlines(), 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                check(False, f"Invalid JSON on data line {line_number}")
                continue
            if not isinstance(row, dict):
                check(False, f"Data line {line_number} must be an object")
                continue
            check_valid = (
                FIELDS <= row.keys()
                and all(isinstance(row.get(key), str) and row[key].strip()
                        for key in ("chunk_id", "doc_title", "text"))
                and row.get("language") in {"en", "km"}
                and all(isinstance(row.get(key), list)
                        for key in ("pdf_pages", "doc_pages"))
                and row.get("image_path") is None
            )
            if not check_valid:
                check(False, f"Invalid fields on data line {line_number}")
                continue
            rows.append(row)
        check(bool(rows), f"Loaded {len(rows)} valid data chunks (guide baseline: 54)")
        check(len({row["chunk_id"] for row in rows}) == len(rows), "Chunk IDs are unique")
        counts = Counter(row["language"] for row in rows)
        check(bool(counts.get("en")) and bool(counts.get("km")),
              f"English chunks: {counts['en']}; Khmer chunks: {counts['km']}")
    except (OSError, UnicodeError):
        check(False, "Cannot read data/data.jsonl as UTF-8")

    print(f"Setup checks: {len(failures)} failure(s). No model download or API call was made.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
