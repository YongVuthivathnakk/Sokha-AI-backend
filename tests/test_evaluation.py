from contextlib import redirect_stdout
import io
import json
from html import escape
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import eval_retrieval


class EvaluationTests(unittest.TestCase):
    def evaluate(self, relevant_hits, off_topic_hits):
        cases = [
            {"q": "តម្លៃ VIP <សាកល្បង>?", "expected_doc": "WERead", "expected_chunk": "correct"},
            {"q": "Mars population?", "expected_doc": None, "expected_chunk": None},
        ]
        config = {"model": "test-model", "threshold": 0.45}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "tests").mkdir()
            (root / "tests" / "eval_questions.json").write_text(json.dumps(cases), encoding="utf-8")
            with patch.object(eval_retrieval, "ROOT", root), patch(
                "sys.argv", ["eval_retrieval.py"]
            ), patch.object(eval_retrieval.rag_core, "settings", return_value=config), patch.object(
                eval_retrieval.rag_core, "data_snapshot", side_effect=AssertionError("Evaluation must use stored Chroma data")
            ), patch.object(
                eval_retrieval.rag_core, "ready_collection",
                return_value=Mock(metadata={"data_sha256": "indexed-fingerprint"}),
            ), patch.object(
                eval_retrieval.rag_core, "retrieve", side_effect=[relevant_hits, off_topic_hits]
            ), patch.object(eval_retrieval.rag_core, "generate") as generate, redirect_stdout(io.StringIO()):
                code = eval_retrieval.main()
                generate.assert_not_called()
            report = json.loads((root / "outputs" / "evaluation.json").read_text(encoding="utf-8"))
            self.assertEqual(report["data_sha256"], "indexed-fingerprint")
            html = (root / "outputs" / "evaluation.html").read_text(encoding="utf-8")
            self.assertIn("data:font/ttf;base64,", html)
            for case in cases:
                self.assertIn(escape(case["q"]), html)
        return code, report

    def hit(self, chunk_id="correct", score=0.7):
        return {"id": chunk_id, "score": score, "meta": {"doc_title": "WERead"}}

    def test_wrong_chunk_fails_despite_correct_document(self):
        code, report = self.evaluate([self.hit("wrong")], [])
        self.assertEqual(report["doc_hit_rate"], 1)
        self.assertEqual(code, 1)
        self.assertFalse(report["passed"])

    def test_off_topic_above_threshold_fails(self):
        code, report = self.evaluate([self.hit()], [self.hit(score=0.5)])
        self.assertEqual(code, 1)
        self.assertEqual(report["off_topic_refused"], 0)

    def test_empty_retrieval_writes_failed_report(self):
        code, report = self.evaluate([], [])
        self.assertEqual(code, 1)
        self.assertIsNone(report["results"][0]["top_score"])

    def test_success_requires_retained_chunk_and_refusal(self):
        code, report = self.evaluate([self.hit()], [self.hit(score=0.399)])
        self.assertEqual(code, 0)
        self.assertTrue(report["passed"])
        self.assertEqual(report["retained_chunk_hit_rate"], 1)
        self.assertEqual(report["off_topic_refused"], 1)


if __name__ == "__main__":
    unittest.main()
