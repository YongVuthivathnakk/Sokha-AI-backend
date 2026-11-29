from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import import_resource3


class ResourceImportTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.folder = self.root / "data" / "resource3_text"
        self.folder.mkdir(parents=True)
        self.dataset = self.root / "data" / "data.jsonl"
        self.original = {"chunk_id": "old", "doc_title": "Original", "text": "Original text"}
        self.dataset.write_text(json.dumps(self.original) + "\n", encoding="utf-8")
        self.before = self.dataset.read_bytes()
        self.section = self.folder / "Guide--Section01.txt"
        self.section.write_bytes("ចំណងជើង\r\n\r\nអត្ថបទខ្មែរ\r\n".encode("utf-8"))
        self.manifest = {"documents": [{
            "source_file": "Guide.docx", "source_sha256": "original-source-hash",
            "sections": [{"file": self.section.name, "sha256": hashlib.sha256(self.section.read_bytes()).hexdigest()}],
        }]}
        self.write_manifest()
        mocker = patch.object(import_resource3, "ROOT", self.root)
        mocker.start()
        self.addCleanup(mocker.stop)

    def write_manifest(self):
        (self.root / "data" / "resource3_manifest.json").write_text(json.dumps(self.manifest), encoding="utf-8")

    def run_import(self):
        with redirect_stdout(io.StringIO()):
            return import_resource3.import_sections()

    def test_import_preserves_original_and_is_idempotent(self):
        self.assertEqual(self.run_import(), 2)
        imported = self.dataset.read_bytes()
        self.assertEqual(self.run_import(), 2)
        self.assertEqual(imported, self.dataset.read_bytes())
        rows = [json.loads(line) for line in imported.decode("utf-8").splitlines()]
        self.assertEqual(rows[0], self.original)
        self.assertEqual(rows[1]["text"], "ចំណងជើង\n\nអត្ថបទខ្មែរ")
        backup = next((self.root / "outputs" / "resource3-ingestion").glob("*.jsonl"))
        self.assertEqual(backup.read_bytes(), self.before)

    def test_missing_manifest_section_does_not_change_dataset(self):
        self.section.unlink()
        (self.folder / "Other--Section02.txt").write_text("Other text", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Missing prepared sections"):
            self.run_import()
        self.assertEqual(self.dataset.read_bytes(), self.before)

    def test_modified_section_does_not_change_dataset(self):
        self.section.write_text("Changed text", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Prepared section changed"):
            self.run_import()
        self.assertEqual(self.dataset.read_bytes(), self.before)

    def test_duplicate_manifest_section_is_rejected(self):
        self.manifest["documents"][0]["sections"] *= 2
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "Duplicate section filename"):
            self.run_import()
        self.assertEqual(self.dataset.read_bytes(), self.before)


if __name__ == "__main__":
    unittest.main()
