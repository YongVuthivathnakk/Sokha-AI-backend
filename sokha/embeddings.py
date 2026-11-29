import os

from .errors import RagError


def load_model(model_name):
    from huggingface_hub import constants, snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError
    try:
        from sentence_transformers import SentenceTransformer
    except (ImportError, OSError) as error:
        if "Application Control" in str(error):
            raise RagError(
                "Windows Application Control blocked an embedding dependency. "
                "Use an approved runtime or ask your administrator to review the blocked library."
            ) from None
        raise RagError(
            "Embedding dependencies could not load. Run python check_setup.py "
            "and verify the Python environment."
        ) from None

    cache_folder = os.getenv("SENTENCE_TRANSFORMERS_HOME") or None
    try:
        cached_path = snapshot_download(model_name, cache_dir=cache_folder, local_files_only=True)
    except LocalEntryNotFoundError:
        cached_path = None
    if cached_path:
        try:
            return SentenceTransformer(cached_path, local_files_only=True)
        except OSError:
            pass
    if constants.HF_HUB_OFFLINE:
        raise RagError("Embedding model is missing or incomplete in the local cache. Disable HF_HUB_OFFLINE and run indexing once with internet access.")
    try:
        return SentenceTransformer(model_name, cache_folder=cache_folder)
    except OSError:
        raise RagError("Cannot download the embedding model. Check your internet connection and DNS, then run indexing again.") from None
