# Sokha-AI-backend

Use Python 3.12. See [MAINTENANCE.md](MAINTENANCE.md) for the module map,
dependency upgrades, index rollback, runtime limits, and frontend verification.
See [FEATURES_API.md](FEATURES_API.md) for saved chats, follow-up questions, source
lookup, document filters, protected text uploads and retry integration.

## Initial setup

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

On Windows, activate it with:

```powershell
.venv\Scripts\Activate.ps1
```

Install the project dependencies:

```bash
python -m pip install -r requirements.txt -c requirements-lock.txt
```

Verify the local setup and data:

```bash
python check_setup.py
```

The checker does not read `.env` or call Gemini. API key validity must be checked separately.

## Run the application

From the project directory, with the virtual environment activated, run:

```bash
uvicorn main:app --reload
```

The API is available at <http://127.0.0.1:8000>. Interactive API documentation is at <http://127.0.0.1:8000/docs>.

## Configure and index the documents

Copy `.env.example` to `.env` if `.env` does not already exist. Set your own
`GEMINI_API_KEY` locally. This is the place to enter your Gemini API key:

```dotenv
GEMINI_API_KEY=your-key-here
GEMINI_MODEL=gemini-3.5-flash-lite
```

If `.env` already exists, update its `GEMINI_MODEL` setting too. Never commit or
share `.env`. Gemini runs through Google's API. A local generation model (Qwen via
Ollama) is needed only if you choose the local option; see the API contract below.
The local embedding model below is used only to search your documents.

| Setting | Default | Purpose |
|---|---|---|
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Gemini model available to your account |
| `LOCAL_MODEL` | `qwen3.5:4b` | Ollama model used when a request picks `"provider":"local"` |
| `LOCAL_LLM_URL` | `http://localhost:11434` | Address of the Ollama server |
| `EMBEDDING_MODEL` | `BAAI/bge-m3` | Multilingual document search |
| `CHROMA_PATH` | `chroma_db` | Local search database |
| `MIN_SCORE` | `0.45` | Minimum cosine similarity to send a source to the LLM |
| `CORS_ORIGINS` | `http://localhost:3000,http://localhost:5173` | Comma-separated frontend origins |
| `MAX_CONCURRENT_REQUESTS` | `4` | Questions answered at the same time (1–64) |
| `GEMINI_TIMEOUT_MS` | `30000` | Gemini request timeout (up to 120000) |
| `EMBEDDING_BATCH_SIZE` | `8` | Chunks embedded per batch while indexing (1–128) |
| `APP_DB_PATH` | `runtime/sokha.sqlite3` | SQLite file for sessions, saved conversations and uploaded documents |
| `ADMIN_API_KEY` | empty | Enables `/admin/*` document uploads; leave empty to keep them disabled |

The first embedding-model download is large (about 2 GB for BGE-M3).
Once downloaded, the backend loads the cached model directly without contacting
Hugging Face. Cached search works without internet access or an `HF_TOKEN`.
An initial download still requires internet access. If you explicitly set
`HF_HUB_OFFLINE=1` with an incomplete cache, the backend explains how to complete it.
For a smaller model, set `EMBEDDING_MODEL=intfloat/multilingual-e5-base`.
E5 query and passage prefixes are applied automatically. Its score distribution
differs, so evaluate and tune `MIN_SCORE` after switching models or source data.
The BGE-M3 threshold of `0.45` rejects all three off-topic evaluation questions;
this small development set does not guarantee rejection of every off-topic question.
For an existing `.env`, update `MIN_SCORE` there as well and restart the API.

```bash
python rag_core.py index
python rag_core.py retrieve "How much is WERead VIP per year?"
python rag_core.py ask "How much is WERead VIP per year?"
```

If Khmer letters look broken in the terminal, use the browser preview:

```powershell
.\.venv\Scripts\python.exe rag_core.py retrieve "What is penetration pricing?" --html
Start-Process .\outputs\khmer_retrieval.html
```

The UTF-8 preview embeds Noto Sans Khmer with larger text and paragraph spacing.
The font and its SIL Open Font License are included under `assets/fonts/`;
the preview also works offline. It displays the original text without JSON formatting and
does not change the stored documents or call Gemini.

Indexing prints `Indexed 93 chunks` for the current dataset. It does not call
Gemini. Repeating it updates existing chunks and removes deleted chunks without
duplicates. Unchanged inputs reuse stored embeddings. A replacement collection is
validated before it becomes active; failed builds preserve the working index.
Reindex whenever data changes. Each model uses its own collection family;
restart the API after changing settings or rebuilding an unavailable index.

Following the [Chroma tutorial](https://www.datacamp.com/tutorial/chromadb-tutorial-step-by-step-guide),
Chroma stores the text, embeddings, IDs, and metadata in a persistent collection.
`data/data.jsonl` is an import source: search reads the stored Chroma collection
and works without that file after indexing. Editing the import file does not
change stored documents until you run `python rag_core.py index` again.
Keep the import file if you want to rebuild the index. `chroma_db/` is Chroma's
managed database storage and must remain available for local persistence.

### Import the resource3 documents

The 39 UTF-8 sections in `data/resource3_text/` come from nine Word documents.
The two PDF counterparts were skipped in favor of their Word versions.
`data/resource3_manifest.json` records source hashes and prepared-section hashes.

```bash
python import_resource3.py
python check_setup.py
python rag_core.py index
```

The importer preserves the original 54 chunks and adds or updates sections using
stable IDs, so rerunning it does not create duplicates. It makes a backup under
`outputs/resource3-ingestion/` before changing the dataset. The combined dataset
contains 93 chunks. Unknown authors and page numbers remain empty; blank form
fields are preserved without inventing values. Importing does not call Gemini.
Missing sections, changed section hashes, and duplicate manifest filenames stop
the import before the dataset is written.

## API contract

Both `uvicorn main:app --reload` and `uvicorn api:app --reload` work.
The embedding model loads once at startup when a current index is available, and
embeds one warm-up text so the first question does not pay the GPU warm-up (about
0.6 s on Apple Silicon). After that a question usually embeds in about 20–60 ms;
after the backend has been idle while memory is busy it can take longer (0.47 s in
the example below, several seconds if it was swapped out).
If setup is incomplete, health checks remain available and questions return 503.

| Endpoint | Purpose |
|---|---|
| `GET /` | Existing welcome message |
| `GET /health` | Process is running: `{"status":"ok"}` |
| `GET /ready` | Current index and loaded model are ready; otherwise 503 |
| `POST /ask` | Answer with document sources |

Request:

```json
{"question":"How much is WERead VIP per year?","k":4,"provider":"gemini"}
```

`provider` is optional: `"gemini"` (default) or `"local"`. The local option calls
an Ollama server (`LOCAL_LLM_URL`, default `http://localhost:11434`) with the model
in `LOCAL_MODEL` (default `qwen3.5:4b`). Install Ollama and run
`ollama pull qwen3.5:4b` first. From the CLI: `python rag_core.py ask "..." --provider local`.

The backend sends `"think": false` to Ollama. Qwen3.5 is a "thinking" model: with
thinking on, it sometimes reasoned until it hit its length limit and returned an empty
answer after 75–90 s (shown as "returned an invalid answer"). With thinking off it
answers in about 2–5 s. If an answer is still cut off, the error says so.

Qwen (about 4–5 GB) and BGE-M3 (about 2.3 GB) together use a lot of memory. On a
16 GB Mac, macOS may move the idle backend to swap, and the next question's
embedding then takes seconds instead of milliseconds. Run `ollama stop qwen3.5:4b`
when you only use Gemini, especially before a demo.

Response format (real response, passage text shortened):

```json
{
  "answer": "WERead VIP is $30 per year [Source 1] [Source 2].",
  "sources": [
    {
      "citation": 1,
      "chunk_id": "weread_agent_guide_chunk_004",
      "doc_title": "ផែនការអាជីវកម្ម WERead",
      "section": "តម្លៃសមាជិកភាព ការបែងចែកប្រាក់ចំណេញ និងប្រភេទភ្នាក់ងារ",
      "score": 0.699,
      "text": "តម្លៃសមាជិកភាព៖ កាត VIP (មួយខែ $5, មួយឆ្...",
      "pages": "6, 7, 8",
      "source_url": "/sources/weread_agent_guide_chunk_004?sha256=c552e18c..."
    },
    {
      "citation": 2,
      "chunk_id": "weread_bp_en_chunk_004",
      "doc_title": "WERead Business Plan (English)",
      "section": "Project Overview, Problem, Advantage & Pricing",
      "score": 0.685,
      "text": "Project: WERead Asia is a subscription-b...",
      "pages": "5, 6",
      "source_url": "/sources/weread_bp_en_chunk_004?sha256=a07e04a4..."
    }
  ],
  "provider": "gemini",
  "timings": {
    "embedding_seconds": 0.4731,
    "search_seconds": 0.0054,
    "retrieval_seconds": 0.494,
    "filter_seconds": 0.0,
    "llm_seconds": 1.041,
    "total_seconds": 1.535
  },
  "retrieval": {"candidates": 4, "kept": 4, "threshold": 0.45, "top_score": 0.699}
}
```

Each source's `citation` is the N of `[Source N]` in the answer; it is never
renumbered. `pages` is left out when a document has no page numbers.

`timings` is for demos and shows each IR stage (the frontend's "IR pipeline" dropdown):

| Field | Stage |
|---|---|
| `embedding_seconds` | Question → BGE-M3 vector |
| `search_seconds` | Chroma top-k cosine-similarity search |
| `retrieval_seconds` | Embedding + search together |
| `filter_seconds` | Dropping passages below `MIN_SCORE` |
| `llm_seconds` | Answer generation; `null` when no passage passed `MIN_SCORE` and the LLM was skipped |
| `total_seconds` | The whole request |

`retrieval` reports the relevance filter: how many passages were retrieved
(`candidates`), how many passed the threshold (`kept`), the `threshold`, and the
best similarity score (`top_score`). It is left out for greetings and other
questions answered without a search.

`k` is optional and must be an integer from 1 to 10. Questions must contain
1–4000 characters after trimming. Missing information returns a short answer in
English or Khmer with an empty sources list. Gemini decides whether the context
supports an answer; this reduces invented answers but does not eliminate them.

Invalid requests return 422, unavailable search returns 503, and LLM (Gemini or
local) failures return 502 with a short error. `/ready` checks search readiness, not API-key validity.

Set `CORS_ORIGINS` to Pranha's actual frontend origin (scheme, host, and port).
The API has no authentication or rate limiting; deploy behind access controls
before exposing paid Gemini access publicly.

Frontend example:

```javascript
const response = await fetch(`${backendUrl}/ask`, {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({ question, k: 4 }),
});
const result = await response.json();
if (!response.ok) throw new Error(result.detail || "Question failed");
```

## Tests and evaluation

```bash
python -m pip install -r requirements-dev.txt
python -m unittest discover -s tests -p "test_*.py" -v
python tests/eval_retrieval.py
python tests/eval_retrieval.py --answers
```

Read the questions and results in your browser for clear Khmer rendering:

```powershell
Start-Process .\outputs\evaluation.html
```

Each evaluation writes this offline HTML report with embedded Noto Sans Khmer.
The terminal shows numbered checks; full questions remain in the HTML and JSON reports.
Evaluation records the fingerprint of the indexed Chroma collection, so it does
not depend on `data/data.jsonl` being available or confuse changed source data with
the data actually searched.

Unit tests use temporary data, a real in-memory Chroma database, fake embeddings,
and mocked Gemini calls. They do not download models or use a real API key.
The evaluation uses the real index: 20 English/Khmer questions and 3 off-topic
questions. `--answers` also calls Gemini and consumes quota. Results are saved to
`outputs/evaluation.json`, including answers for manual review. Document and exact
chunk hit rates are separate: finding a document does not prove the correct fact
was found. Source checks do not prove answer accuracy. Without `--answers`,
the evaluation checks whether off-topic questions are rejected by the score threshold,
without calling Gemini. Passing requires at least 80% document, exact-chunk, and
retained-chunk hit rates, plus rejection of every off-topic evaluation question.
Use `--min-hit-rate` and `--min-chunk-hit-rate` to change the acceptance targets.

Verified on November 29, 2026, using BGE-M3, 93 chunks, `k=4`, and `MIN_SCORE=0.45`:
99 automated tests pass (rerun December 22, 2026). An API check using real embeddings and ChromaDB also
confirmed all three off-topic refusals without making Gemini calls.
20/20 document hits, 18/20 exact-chunk hits, and 3/3 off-topic threshold refusals.
The two chunk misses concern cafe pricing versus brands and WEBuy target customers.
Review these cases before claiming answer quality. Live Gemini evaluation remains
deferred until the team configures its key and chooses to run `--answers`.

For interrupted package downloads, update pip before retrying:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
```

## Team handoff

Ann owns the RAG core and API, Det owns the source data, Pranha owns the web app,
and Nakk coordinates setup and evaluation. The current documents describe business
plans and business models; legal coverage requires suitable final source data.
Frontend integration and deployment must be checked in their respective projects.
