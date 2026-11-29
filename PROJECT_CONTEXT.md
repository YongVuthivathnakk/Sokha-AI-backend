# Sokha AI Backend Project Context

Last reviewed: November 29, 2026.

## Project overview

Sokha AI is a document-based business assistant for Khmer and English questions.
This repository contains its backend: document import, embedding, ChromaDB search,
Gemini answer generation, and a FastAPI interface for the separate frontend.

The project uses Retrieval-Augmented Generation, or RAG. It searches the supplied
documents for relevant passages, then sends those passages and the question to
Gemini to produce an answer with sources.

The current documents cover business plans, business models, marketing, pricing,
and sales planning forms. Legal coverage would require suitable legal documents.

## Repository and team context

- Workspace: `C:\Users\Ann\Documents\sokha-ai-backend`
- Backend repository: `https://github.com/YongVuthivathnakk/Sokha-AI-backend`
- Frontend repository: `https://github.com/YongVuthivathnakk/Sokha-AI`
- Current branch: `feature/rag-core-completion`
- Reviewed commit: `7940445` — `completation of backend/chromadb/finalize config`
- The branch tracks `origin/feature/rag-core-completion`.
- The working tree was clean before this context file was created.

Documented team roles: Ann owns the RAG core and API, Det supplies source data,
Pranha owns the frontend, and Nakk coordinates the project and evaluation.

## Technology and responsibilities

| Component | Responsibility |
|---|---|
| Python | Backend implementation and command-line tools |
| FastAPI and Uvicorn | HTTP API and local development server |
| Sentence Transformers with `BAAI/bge-m3` | Multilingual document and question embeddings |
| ChromaDB `PersistentClient` | Persistent vectors, document text, IDs, and metadata |
| Google Gen AI SDK | Gemini API requests |
| `python-dotenv` | Local configuration loading |
| Noto Sans Khmer | Readable Khmer text in browser reports |

The embedding model runs locally. Gemini answer generation runs through Google's
API. Document import and retrieval work without a Gemini API key.

## Current data

The collection contains **93 chunks across 21 distinct document titles**:

| Dataset portion | Chunks |
|---|---:|
| Original business documents | 54 |
| Newly prepared resource3 documents | 39 |
| Total | 93 |

There are 74 Khmer chunks and 19 English chunks. Each stored BGE-M3 vector has
1,024 dimensions. Stored IDs, text, metadata, and vectors have been checked, and
the indexed dataset fingerprint matches the current import dataset.

The new source folder is:

```text
C:\Users\Ann\Documents\data\resouce3
```

It contains six `.DOC` files, three `.docx` files, and two PDFs. The two PDFs are
counterparts of Word documents; their Word versions were selected for extraction.
Nine Word documents produced 39 UTF-8 text sections. Original documents were kept
unchanged, and seven tables were preserved. Blank form fields were not filled in.

### Storage layout

```text
data/
  data.jsonl                    Combined import dataset
  data_before_resource3.jsonl   Original dataset backup
  resource3_text/               39 prepared UTF-8 text sections
  resource3_manifest.json       Source and prepared-file hashes

chroma_db/                      Chroma-managed persistent database
assets/fonts/                   Khmer font and license
outputs/                        Generated reports and additional backups
```

One JSONL file can contain chunks from many documents. Each line represents one
chunk with its own document title and metadata.

`data/data.jsonl` prepares data for import or rebuilding. Once indexed, retrieval
reads text and metadata from ChromaDB and does not require the JSONL file to remain
available. Editing the JSONL file does not change the stored collection until
indexing is run again. Keep both the import dataset and Chroma's managed storage
for their respective purposes.

## Data preparation and indexing flow

1. Extract document text and preserve headings and table structure.
2. Save related sections as UTF-8 files under `data/resource3_text/`.
3. Run `import_resource3.py` to merge sections into `data/data.jsonl`.
4. Run `check_setup.py` to validate dependencies, Git exclusions, and data fields.
5. Run `rag_core.py index` to embed and store the combined dataset in ChromaDB.

The importer uses stable IDs derived from filenames, so repeated imports do not
create duplicates. It checks manifest hashes and missing or duplicate sections
before writing, preserves existing records, and creates a backup before changes.
New records include source filenames and source hashes when available. Unknown
authors, publishers, and page numbers remain empty.

Indexing embeds the document title, section, and text together. It stores text,
embeddings, and scalar metadata using `upsert`, then removes Chroma records whose
IDs are no longer in the combined dataset. List metadata is converted to strings.

## Question and answer flow

```text
Frontend question
  -> POST /ask
  -> Validate and trim question
  -> Embed question using the same model as the documents
  -> Search ChromaDB for the top K chunks
  -> Keep chunks at or above MIN_SCORE
  -> Return an unknown-information message if none remain
  -> Build context and question prompt
  -> Call Gemini
  -> Validate the generated answer and citations
  -> Return answer and sources
```

The default `k` is 4. The default similarity threshold is `0.45`. Similarity scores
are search measurements, not probabilities that an answer is correct.

The prompt instructs Gemini to use the supplied context, answer in the question's
language, distinguish conflicting document prices or dates, and acknowledge
missing information. Generated source IDs and citation markers are validated.
These checks reduce unsupported answers; they do not guarantee factual accuracy.

Reranking, an optional second stage that reorders search results, is not implemented.

## Main files

| File | Purpose |
|---|---|
| `rag_core.py` | Configuration, model loading, indexing, retrieval, prompts, Gemini, and CLI |
| `main.py` | FastAPI application, startup, request validation, CORS, and endpoints |
| `api.py` | Re-exports the application from `main.py` |
| `import_resource3.py` | Imports prepared resource3 sections with validation and backups |
| `check_setup.py` | Checks dependencies, runtime imports, Git safety, and dataset structure |
| `retrieval_preview.py` | Generates readable search and evaluation HTML reports |
| `tests/test_backend.py` | Core RAG and API tests |
| `tests/test_model_loading.py` | Cached loading, first download, offline, and network-error tests |
| `tests/test_import_resource3.py` | Import preservation, duplicate, hash, and missing-file tests |
| `tests/test_evaluation.py` | Evaluation acceptance and report checks |
| `tests/eval_retrieval.py` | Real-index retrieval evaluation; optional Gemini answer checks |
| `tests/eval_questions.json` | 20 relevant bilingual questions and 3 off-topic questions |
| `README.md` | Setup, configuration, API, import, and testing instructions |
| `PROJECT_COMPLETION_GUIDE.md` | Original phased project and teaching guide |

## Configuration

Local settings belong in `.env`, which is excluded from Git. `.env.example` is the
shareable template. Do not put a real API key into this document or the frontend.

| Variable | Current default or selected value |
|---|---|
| `GEMINI_API_KEY` | Private value in local `.env` |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` |
| `EMBEDDING_MODEL` | `BAAI/bge-m3` |
| `CHROMA_PATH` | `chroma_db` |
| `MIN_SCORE` | `0.45` |
| `CORS_ORIGINS` | `http://localhost:3000,http://localhost:5173` |

The model loader first opens the downloaded embedding model from the local cache,
avoiding Hugging Face requests when that cache is complete. Initial downloads
require internet access. Missing or incomplete caches produce an actionable error
when offline mode is enabled. Cached retrieval has been tested with DNS resolution
and socket connections deliberately blocked.

## API contract

| Endpoint | Purpose |
|---|---|
| `GET /` | Welcome response |
| `GET /health` | Process health |
| `GET /ready` | Indexed collection and embedding model readiness |
| `GET /docs` | Interactive API documentation |
| `GET /doc` | Redirect to `/docs` |
| `POST /ask` | Answer a document-based question with sources |

Example request:

```json
{"question":"What is penetration pricing?","k":4}
```

Response structure:

```json
{
  "answer": "An answer citing [Source 1].",
  "sources": [
    {"doc_title":"Source document","section":"Section02","score":0.658}
  ]
}
```

Questions must contain 1–4,000 characters after trimming. `k` must be an integer
from 1 to 10. Invalid input returns 422, unavailable retrieval returns 503, and
Gemini generation failures return 502 with a short explanation. Readiness checks
do not validate Gemini credentials or quota.

## Verification status

| Check | Latest verified result |
|---|---|
| Automated test suite | 44 tests passed; rerun during this review |
| Chroma and import dataset | 93 chunks; matching fingerprint |
| Expected document retrieval | 20/20 relevant questions |
| Exact expected chunk retrieval | 18/20 relevant questions |
| Off-topic threshold refusals | 3/3 |
| Additional retrieval smoke checks | 4/4 passed |
| Cached model without network access | Passed |
| Khmer browser rendering | Noto Sans Khmer used; displayed text preserved |
| Live Gemini example | `/ask` returned HTTP 200 with an answer and source |

The additional smoke checks cover penetration pricing, marketing SMART goals,
sales-tracking fields, and the original WERead annual VIP price.

The live Gemini example answered the penetration-pricing question using the pricing
document, Section02. The older `gemini-2.5-flash` setting had returned an unavailable
model error; the local configuration was updated to `gemini-3.5-flash-lite`.

The complete evaluation with `--answers` has not been run. A successful live example
does not establish answer quality across all English and Khmer questions.

Generated reports include `outputs/evaluation.json`, `outputs/evaluation.html`, and
`outputs/khmer_retrieval.html`. Reports and local backups under `outputs/` are ignored
by Git and may need to be regenerated in a fresh checkout.

## Main development commands

Run these from the backend workspace in PowerShell.

Start the API:

```powershell
.\.venv\Scripts\python.exe -m uvicorn api:app --reload
```

Validate setup and run automated tests:

```powershell
.\.venv\Scripts\python.exe check_setup.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
```

Import prepared sections and rebuild ChromaDB after data changes:

```powershell
.\.venv\Scripts\python.exe import_resource3.py
.\.venv\Scripts\python.exe rag_core.py index
```

Search without Gemini and open readable Khmer output:

```powershell
.\.venv\Scripts\python.exe rag_core.py retrieve "What is penetration pricing?" --html
Start-Process .\outputs\khmer_retrieval.html
```

Evaluate retrieval without Gemini:

```powershell
.\.venv\Scripts\python.exe tests/eval_retrieval.py
Start-Process .\outputs\evaluation.html
```

## Remaining work and limits

1. **Connect the frontend.** The reviewed GitHub frontend still uses `demoResponse`
   in `components/ChatWorkspace.tsx`, with no request to `/ask`. Replace simulated
   replies with backend requests and display answers, sources, loading, and errors.
2. **Evaluate generated answers.** Run the optional `--answers` evaluation when API
   usage is intended, then manually review factual accuracy and Khmer readability.
3. **Improve the two retrieval misses.** The current top-four results miss the exact
   expected chunk for cafe pricing relative to brands and WEBuy target customers.
4. **Verify deployment and integration.** Set the actual frontend origin in CORS and
   verify the hosted backend address. Authentication and rate limiting are not
   implemented; access controls are needed before unrestricted public paid API use.
5. **Confirm team review and merge.** The reviewed branch tracks its remote. Pull
   request review, merging, and production deployment were not verified here.

Future changes should preserve the `answer` and `sources` response contract,
original document wording, readable Khmer rendering, and source-independent Chroma
retrieval. Reindex deliberately after changing the import dataset, and report
retrieval measurements separately from generated-answer accuracy.
