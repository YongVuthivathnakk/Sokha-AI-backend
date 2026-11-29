import os
import builtins
from types import ModuleType
import unittest
from unittest.mock import Mock, call, patch, sentinel

from huggingface_hub.errors import LocalEntryNotFoundError
import rag_core


class ModelLoadingTests(unittest.TestCase):
    def setUp(self):
        rag_core._load_model.cache_clear()
        self.addCleanup(rag_core._load_model.cache_clear)
        module = ModuleType("sentence_transformers")
        self.factory = module.SentenceTransformer = Mock(return_value=sentinel.model)
        self.snapshot = Mock(return_value="cached/model")
        for mocker in (
            patch.dict("sys.modules", {"sentence_transformers": module}),
            patch.object(rag_core, "settings", return_value={"model": "BAAI/bge-m3"}),
            patch("huggingface_hub.snapshot_download", self.snapshot),
            patch("huggingface_hub.constants.HF_HUB_OFFLINE", False),
            patch.dict(os.environ, {"SENTENCE_TRANSFORMERS_HOME": ""}),
        ):
            mocker.start()
            self.addCleanup(mocker.stop)

    def test_cached_model_uses_local_path_without_download(self):
        self.assertIs(rag_core._load_model(), sentinel.model)
        self.snapshot.assert_called_once_with("BAAI/bge-m3", cache_dir=None, local_files_only=True)
        self.factory.assert_called_once_with("cached/model", local_files_only=True)

    def test_missing_cache_allows_first_download(self):
        self.snapshot.side_effect = LocalEntryNotFoundError("missing")
        self.assertIs(rag_core._load_model(), sentinel.model)
        self.factory.assert_called_once_with("BAAI/bge-m3", cache_folder=None)

    def test_offline_missing_cache_gives_actionable_error(self):
        self.snapshot.side_effect = LocalEntryNotFoundError("missing")
        with patch("huggingface_hub.constants.HF_HUB_OFFLINE", True):
            with self.assertRaisesRegex(rag_core.RagError, "Disable HF_HUB_OFFLINE"):
                rag_core._load_model()
        self.factory.assert_not_called()

    def test_incomplete_cache_can_download_missing_files(self):
        self.factory.side_effect = [OSError("missing weights"), sentinel.model]
        self.assertIs(rag_core._load_model(), sentinel.model)
        self.assertEqual(self.factory.call_args_list, [
            call("cached/model", local_files_only=True), call("BAAI/bge-m3", cache_folder=None)
        ])

    def test_network_failure_returns_clear_error(self):
        self.snapshot.side_effect = LocalEntryNotFoundError("missing")
        self.factory.side_effect = OSError("private diagnostic details")
        with self.assertRaisesRegex(rag_core.RagError, "internet connection and DNS") as caught:
            rag_core._load_model()
        self.assertNotIn("private diagnostic", str(caught.exception))

    def test_application_control_failure_explains_runtime_blocker(self):
        original = builtins.__import__
        def blocked_import(name, *args, **kwargs):
            if name == "sentence_transformers":
                raise ImportError("DLL load failed: An Application Control policy has blocked this file.")
            return original(name, *args, **kwargs)
        with patch("builtins.__import__", side_effect=blocked_import):
            with self.assertRaisesRegex(rag_core.RagError, "Windows Application Control"):
                rag_core._load_model()

    def test_import_failure_does_not_expose_dependency_details(self):
        original = builtins.__import__
        def broken_import(name, *args, **kwargs):
            if name == "sentence_transformers":
                raise ImportError("private diagnostic details")
            return original(name, *args, **kwargs)
        with patch("builtins.__import__", side_effect=broken_import):
            with self.assertRaisesRegex(rag_core.RagError, "check_setup.py") as caught:
                rag_core._load_model()
        self.assertNotIn("private diagnostic", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
