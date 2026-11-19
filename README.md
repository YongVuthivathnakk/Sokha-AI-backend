# Sokha-AI-backend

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
python -m pip install -r requirements.txt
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
share `.env`. Gemini runs through Google's API; no local generation model is needed.
The local embedding model below is used only to search your documents.

| Setting | Default | Purpose |
|---|---|---|
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Gemini model available to your account |
| `EMBEDDING_MODEL` | `BAAI/bge-m3` | Multilingual document search |
| `CHROMA_PATH` | `chroma_db` | Local search database |
| `MIN_SCORE` | `0.35` | Minimum cosine similarity to send a source to Gemini |
| `CORS_ORIGINS` | `http://localhost:3000,http://localhost:5173` | Comma-separated frontend origins |

The first embedding-model download is large (about 2 GB for BGE-M3).
For a smaller model, set `EMBEDDING_MODEL=intfloat/multilingual-e5-base`.
E5 query and passage prefixes are applied automatically. Its score distribution
differs, so evaluate and tune `MIN_SCORE` after switching models. The default
threshold is a starting point, not a measured accuracy guarantee.

```bash
python rag_core.py index
python rag_core.py retrieve "How much is WERead VIP per year?"
python rag_core.py ask "How much is WERead VIP per year?"
```

Indexing prints `Indexed 54 chunks` for the current dataset. It does not call
Gemini. Repeating it updates existing chunks and removes deleted chunks without
duplicates. Reindex whenever data changes. Each model uses its own collection;
restart the API after changing settings or rebuilding an unavailable index.

## API contract

Both `uvicorn main:app --reload` and `uvicorn api:app --reload` work.
The embedding model loads once at startup when a current index is available.
If setup is incomplete, health checks remain available and questions return 503.

| Endpoint | Purpose |
|---|---|
| `GET /` | Existing welcome message |
| `GET /health` | Process is running: `{"status":"ok"}` |
| `GET /ready` | Current index and loaded model are ready; otherwise 503 |
| `POST /ask` | Answer with document sources |

Request:

```json
{"question":"How much is WERead VIP per year?","k":4}
```

Response format (illustrative scores):

```json
{
  "answer": "WERead VIP costs $30 per year [Source 1].",
  "sources": [
    {"doc_title":"WERead Business Plan (English)","section":"Project Overview, Problem, Advantage & Pricing","score":0.8}
  ]
}
```

`k` is optional and must be an integer from 1 to 10. Questions must contain
1–4000 characters after trimming. Missing information returns a short answer in
English or Khmer with an empty sources list. Gemini decides whether the context
supports an answer; this reduces invented answers but does not eliminate them.

Invalid requests return 422, unavailable search returns 503, and Gemini failures
return 502 with a short error. `/ready` checks search readiness, not API-key validity.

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

Unit tests use temporary data, a real in-memory Chroma database, fake embeddings,
and mocked Gemini calls. They do not download models or use a real API key.
The evaluation uses the real index: 20 English/Khmer questions and 3 off-topic
questions. `--answers` also calls Gemini and consumes quota. Results are saved to
`outputs/evaluation.json`, including answers for manual review. Document and exact
chunk hit rates are separate: finding a document does not prove the correct fact
was found. Source checks do not prove answer accuracy. Without `--answers`,
off-topic refusal is not tested. The default minimum document hit rate is 80%.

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
