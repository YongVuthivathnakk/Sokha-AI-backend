# Maintaining Sokha AI

## Project structure

| File | Responsibility |
|---|---|
| `main.py`, `api.py` | Compatible ASGI entry points |
| `rag_core.py` | Public Python/CLI interface and RAG orchestration |
| `sokha/web.py` | Routes, startup/shutdown, request limits, diagnostics |
| `sokha/schemas.py` | Frontend request and response contracts |
| `sokha/config.py` | Environment settings and validation |
| `sokha/embeddings.py` | Cached model loading and download errors |
| `sokha/data.py` | Import dataset validation and metadata conversion |
| `sokha/indexing.py` | Index builds, embedding reuse, active index and rollback |
| `sokha/retrieval.py` | Question validation and vector search |
| `sokha/generation.py` | Gemini lifecycle, prompts, citations and provider errors |
| `sokha/errors.py` | Shared error types |
| `sokha/conversations.py` | Session ownership, saved chats and retry state |
| `sokha/documents.py` | Managed document drafts and publishing |
| `sokha/chat.py` | Greetings and follow-up reference detection |
| `sokha/features_api.py`, `sokha/document_api.py` | Feature endpoints |
| `sokha/api_dependencies.py` | Protected administration and persistent-store dependencies |

Keep new behavior in its owning module. Keep `rag_core.py` wrappers compatible
with existing CLI users, evaluation scripts, and tests. The existing grouped
citation normalization and source passages are preserved.

## Development and upgrades

Use Python 3.12 and an isolated virtual environment. The direct requirements and
`requirements-lock.txt` record the tested Windows environment, including transitive
dependencies. Other operating systems need their own installation verification.

```powershell
python -m pip install -r requirements-dev.txt -c requirements-lock.txt
python -m pip check
python -m unittest discover -s tests -p "test_*.py" -v
python rag_core.py --help
```

For an upgrade, create a branch and a fresh Python 3.12 environment. Change one
direct dependency at a time, resolve its dependencies, and update its requirement.
Regenerate `requirements-lock.txt` with `python -m pip freeze` from that clean
environment. Do not freeze credentials, editable installations, or local paths.
Run the commands above plus retrieval evaluation before merging. Review SDK API
changes against official documentation. GitHub Actions runs installation,
dependency checks, tests and the CLI smoke check on Windows.

## Runtime settings

Add these optional values to `.env`; restart after changes:

| Setting | Default | Allowed range |
|---|---|---|
| `MAX_CONCURRENT_REQUESTS` | 4 | 1–64 per worker |
| `GEMINI_TIMEOUT_MS` | 30000 | 1–120000 milliseconds |
| `EMBEDDING_BATCH_SIZE` | 8 | 1–128 |

Requests above the configured in-flight `/ask` limit return 503 with
`Retry-After: 2`. This is an admission limit, not user authentication or a quota.
Keep paid access behind authentication and rate limits before public deployment.
Start with one API worker: every worker loads a separate embedding model and has
its own request limit. Increase limits only after measuring RAM and latency.

The API lazily reuses Gemini clients until shutdown. CLI calls use scoped clients.
Every HTTP response gets a server-generated `X-Request-ID`. The `sokha.web` logger
records request ID, method, response status and total duration at INFO level.
Configure the deployment logging system to enable this logger. Requests, document
text, and API keys are not logged. Provider 502 responses remain distinct from
normal document refusals. `/ready` checks retrieval, not Gemini account access.

## Safe document updates and rollback

Back up the complete Chroma directory with the server stopped before upgrades.
Preserve the import dataset and source documents separately.

```powershell
python rag_core.py index
python tests/eval_retrieval.py
```

The first build after this upgrade accepts the existing collection and introduces
a registry collection pointing to a validated replacement. Source JSONL is needed
only for rebuilding. Searches still use stored Chroma text and embeddings.

Indexing uses a process lock per model collection. It builds in batches, reuses
embeddings when title/section/text are unchanged, and updates the active pointer
after validating the replacement. Metadata-only updates reuse embeddings too.
An identical dataset skips the rebuild. Failed builds leave the active index in
place. Existing requests may finish against the earlier collection.

```powershell
python rag_core.py rollback
```

Rollback switches to the previous validated collection. It does not edit the
import dataset. Previously built collections are retained so in-flight searches
remain valid; storage grows across updates. Remove obsolete collections only in
a planned maintenance window after backing up, verifying active/previous names,
and stopping readers. Failed or interrupted builds may leave an inactive
collection; it does not become active. Retaining candidates also avoids deleting
an index after an ambiguous pointer-write failure. A server started without a valid index
still needs restarting after indexing.

When changing embedding preprocessing or model weights, bump the collection
version suffix (`:v1`) in `sokha/config.py` and rebuild. Do not reuse old vectors
across incompatible embedding pipelines. The first build of a new version needs
its source data and complete embeddings.

## Frontend acceptance

Both `uvicorn main:app` and `uvicorn api:app` remain supported. In production,
omit `--reload`. `/ask` still accepts `question` and optional `k`; answers retain
the current `answer` and `sources` shape, including citation number, chunk ID,
document title, section, score, passage text, and optional pages.

Check `/health`, `/ready`, an English and Khmer supported question, an unrelated
question, source links, and the busy/provider error states from the frontend.
Use `X-Request-ID` when reporting failures. A backend test pass alone does not
prove deployed frontend integration or answer accuracy.

`python tests/eval_retrieval.py` checks the real local index without Gemini.
`python tests/eval_retrieval.py --answers` consumes Gemini quota: review the saved
answers against their passages. Source presence alone does not prove factual
accuracy. Run live answer checks in the team's configured test environment.

## Local runtime blocker

The local real-retrieval check on November 29, 2026 could open the 93-chunk index,
but Windows Application Control blocked a scikit-learn native DLL during embedding
dependency import. Automated tests use fake embeddings and pass independently of
this runtime check. Ask the system administrator to review the blocked library
or test in an approved environment; do not treat the local retrieval evaluation
as passed. Live Gemini and deployed frontend verification remain separate checks.

## Reference APIs

- [FastAPI lifespan](https://fastapi.tiangolo.com/advanced/events/)
- [FastAPI lifespan testing](https://fastapi.tiangolo.com/advanced/testing-events/)
- [Chroma collections](https://cookbook.chromadb.dev/core/collections/)
