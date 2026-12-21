import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from sokha.config import load_settings
from sokha.errors import RagError
from sokha.generation import client_session, request_client


class RuntimeTests(unittest.TestCase):
    def test_invalid_settings_fail_before_serving(self):
        with tempfile.TemporaryDirectory() as directory:
            for name, value in (("MIN_SCORE", "nan"), ("MAX_CONCURRENT_REQUESTS", "0"),
                                ("GEMINI_TIMEOUT_MS", "invalid"), ("EMBEDDING_BATCH_SIZE", "129"),
                                ("GEMINI_MODEL", " ")):
                with self.subTest(name=name), patch.dict(os.environ, {name: value}, clear=True):
                    with self.assertRaises(RagError):
                        load_settings(Path(directory))

    def test_managed_client_is_reused_and_closed_at_shutdown(self):
        with patch("google.genai.Client") as factory:
            with client_session():
                with request_client("test-key", 30000) as first:
                    pass
                with request_client("test-key", 30000) as second:
                    pass
                self.assertIs(first, second)
                factory.assert_called_once()
                factory.return_value.close.assert_not_called()
            factory.return_value.close.assert_called_once()

    def test_client_is_recreated_after_shutdown(self):
        with patch("google.genai.Client") as factory:
            for _ in range(2):
                with client_session():
                    with request_client("test-key", 30000):
                        pass
            self.assertEqual(factory.call_count, 2)
            self.assertEqual(factory.return_value.close.call_count, 2)
