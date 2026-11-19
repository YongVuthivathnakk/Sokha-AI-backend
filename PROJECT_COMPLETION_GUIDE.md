# Sokha AI Backend: How to Complete the Project

> **For Claude Code. Read this whole file first.**
> Ann is a student. Her English is intermediate. She is learning, not only finishing.
> - Use **simple English**. Explain every hard or technical term the first time you use it.
> - Use **small examples and tables**. Avoid long text.
> - Work **one step at a time**. After each step, ask Ann to run it and show the output.
> - Never do the whole project in one go. Let Ann type the key lines.
> - Also read `RAG_CORE_GUIDE.md` if it exists. It has the key terms and the teaching plan.

---

## STEP 0: Read the project first (do this before anything else)

The project may already contain code, and some parts may be done. **Do not assume an empty folder.
Do not overwrite existing files.** First look, then report to Ann.

Run these (read-only commands):

```bash
pwd
git status
git log --oneline -n 15
git branch -a
ls -la
find . -path ./.venv -prune -o -path ./chroma_db -prune -o -path ./.git -prune -o -type f -print
```

Then read each file that exists:

| File | What to check |
|---|---|
| `README.md` | What the team already wrote |
| `requirements.txt` | Which packages are listed |
| `.gitignore` | Does it ignore `.env`, `.venv/`, `chroma_db/`? |
| `.env.example` | Names of the settings |
| `rag_core.py` | Which of the 5 RAG steps exist and work |
| `api.py` | Does an API exist? Does `/ask` exist? CORS? |
| `check_setup.py` | Does it exist and pass? |
| `data/data.jsonl` | Exists? How many lines? Same fields as below? |
| `tests/` or other folders | Existing tests or scripts |

**Safety rules for Step 0:**
- **Never print or read the contents of `.env`.** It holds the secret API key. Only check that the file exists.
- If `.env` appears in `git status` as tracked or staged, **stop and tell Ann immediately.**
- Do not run `index` or install packages yet.

Then show Ann a **status table** like this, filled with what you found:

| Part | Status (Done / Partly / Missing) | Notes |
|---|---|---|
| Folder layout | | |
| `.venv` and `requirements.txt` | | |
| `.env` / `.env.example` / `.gitignore` | | |
| `data/data.jsonl` | | |
| Embed + store (ChromaDB) | | |
| Retrieve | | |
| Build prompt | | |
| Call LLM | | |
| `ask()` function | | |
| `api.py` (`/ask`, `/health`, CORS) | | |
| Tests / evaluation | | |
| README | | |

Ask Ann: **"Is this correct? Which part do you want to do first?"**
Then skip every step below that is already done, and only fix or extend what is missing.
If existing code differs from this guide, **keep the existing code and explain the
difference**. Do not rewrite it without Ann's agreement.

---

## About the project

| Item | Info |
|---|---|
| Name | Sokha AI (RAG chatbot, backend) |
| Repo | `YongVuthivathnakk/Sokha-AI-backend` (created by the leader, Nakk) |
| Ann's role | **RAG Core** = backend: Embed, ChromaDB, Retrieve, Build Prompt, Call LLM, API |
| Flow | `Setup (Nakk) -> [Data (Det) | RAG Core (Ann) | Web App (Pranha)] -> Integrate (All) -> Evaluate (Nakk) -> Finish (All)` |
| Data | `data/data.jsonl`, 54 chunks (35 Khmer, 19 English), business model and business plan text |
| Language | Khmer and English, so the embedding model **must be multilingual** |

**One open question to ask Ann:** the course project may be a *legal* chatbot for small
businesses, but the current data is *business plan* text, not legal text. Ask whether the
final data will change. If it will, the code stays the same and only the prompt wording
and the test questions change.

**Data fields (one JSON object per line):**
`chunk_id`, `doc_title`, `author`, `publisher`, `language`, `chunk_type`, `pdf_pages` (list),
`doc_pages` (list), `section`, `text`, `image_path` (always null).

---

## The phases

Follow in order. Mark each as done with Ann. Skip what Step 0 shows is already done.

### Phase 1: Verify the setup

Goal: the project runs on Ann's computer.

```bash
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python check_setup.py
```

Done when: every line shows `[OK]`.
If `check_setup.py` does not exist, write it with Ann (it checks packages, the API key
name in `.env`, and the data file line count).

### Phase 2: Embed and store (build the index)

Goal: all 54 chunks are vectors in ChromaDB.

Key ideas to teach: embedding, vector, ChromaDB, cosine similarity, `upsert`.

```bash
python rag_core.py index
```

| Rule | Reason |
|---|---|
| Embedding model: `BAAI/bge-m3` (or `intfloat/multilingual-e5-base` if the laptop is weak) | Works for Khmer + English |
| Embed `title | section` + `text` together | Helps search find the right document |
| Metadata: strings/numbers only | ChromaDB rejects lists and `None`. Join `doc_pages` into a string. Skip `image_path`. |
| Use `upsert`, not `add` | No duplicates when run twice |
| First run downloads about 2 GB | Warn Ann; it happens once |

Done when: it prints `Indexed 54 chunks`.

### Phase 3: Retrieve (test the search alone, no LLM)

Goal: the top 4 chunks are correct for a question.

```bash
python -c "from rag_core import retrieve; [print(h['score'], h['meta']['doc_title'], '|', h['meta']['section']) for h in retrieve('How much is WERead VIP per year?')]"
```

Done when: the test questions in section "Test questions" return the expected document
in the top 4. Test both English and Khmer. If results are random, check the embedding
model first, then the text that is embedded. Do not tune the prompt yet.

### Phase 4: Build prompt and call the LLM

Goal: a good answer, in the user's language, with sources.

The prompt has 3 parts:

| Part | Content |
|---|---|
| System rules | Use ONLY the context. Reply in the user's language. Say "I don't have this information" if missing. List sources. |
| Context | Retrieved chunks, numbered `[Source 1]`, `[Source 2]` |
| Question | The user's question |

Teach: **hallucination** (the LLM makes up an answer) and how the "only use context"
rule reduces it. The API key must come from `.env` through `python-dotenv`, never from code.

Done when: `python rag_core.py ask "..."` returns a correct answer and a sources list.

### Phase 5: The `ask()` function (the contract)

Everything above ends in one function. Pranha and the web app depend on it.

```python
ask(question: str, k: int = 4) -> {
    "answer": str,
    "sources": [{"doc_title": str, "section": str, "score": float}]
}
```

**Do not change this return format** without telling Ann, because teammates build on it.

### Phase 6: Improve quality (optional, one at a time, measure each)

| Idea | Why |
|---|---|
| "I don't know" threshold | If the best score is below a number (for example 0.35), skip the LLM and say there is no answer. Stops answers to off-topic questions. |
| Tune `TOP_K` (3 to 6) | Too small misses facts; too large adds noise |
| Handle empty or very short questions | Return a clear message, not a crash |
| Catch LLM errors (timeout, bad key) | Return a friendly error message |
| Log question, top sources, scores | Helps Nakk during Evaluate |

Change one thing, re-run the test questions, keep the change only if results get better.

### Phase 7: The API (`api.py`) for Pranha

Goal: the web app can call the backend over HTTP.

| Endpoint | Input | Output |
|---|---|---|
| `GET /health` | none | `{"status": "ok"}` |
| `POST /ask` | `{"question": "text"}` | `{"answer": "...", "sources": [...]}` |

- Use FastAPI. Add **CORS** (it lets the browser on another address call the API).
  Ask Pranha for the frontend address and put it in `allow_origins`.
- Load the embedding model **once** at startup, not on every request (it is slow).
- Return a clear error for an empty question.

```bash
uvicorn api:app --reload
# open http://127.0.0.1:8000/docs  to test by hand
curl -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "How much is WERead VIP per year?"}'
```

Done when: `/docs` and `curl` both return a correct answer. Then give Pranha the table above.

### Phase 8: Tests and evaluation help

Make a small file `tests/eval_questions.json`:

```json
[
  {"q": "How much is WERead VIP per year?", "expected_doc": "WERead Business Plan (English)"},
  {"q": "What is the Parking Cafe break-even point?", "expected_doc": "ផែនការអាជីវកម្មហាងកាហ្វេ Parking Cafe"}
]
```

and `tests/eval_retrieval.py` that, for each question, runs `retrieve()` and checks if
`expected_doc` is in the top K. Print a table: question, hit (yes/no), top score,
then the **hit rate** (hits / total). Aim for 20 questions, mixed English and Khmer, plus
3 off-topic questions that should get "I don't know". Nakk can reuse this in Evaluate.

### Phase 9: Git workflow

```bash
git checkout -b feature/rag-core
git add <specific files>          # never "git add ." without checking git status
git status                        # .env must NOT be listed
git commit -m "Describe what changed"
git push -u origin feature/rag-core
```

Then open a **Pull Request** on GitHub for Nakk to review. Commit after each finished
phase, with a clear message. Never commit `.env`, `.venv/`, or `chroma_db/`.

### Phase 10: Integrate and finish

| Task | Done when |
|---|---|
| README updated: install, `index`, `uvicorn`, endpoint table, owners | A teammate can run it from the README alone |
| Pranha's web app calls `/ask` | The website shows answer + sources |
| Det's final data indexed | Index count matches the new `data.jsonl` |
| Evaluate with Nakk | Hit rate and answer quality reported |
| Short summary for the final report | Ann can explain the 5 RAG steps in her own words |

---

## Test questions

| # | Question | Expected source |
|---|---|---|
| 1 | How much is WERead VIP per year? | WERead Business Plan (English): $30/year |
| 2 | តម្លៃ VIP WERead មួយខែប៉ុន្មាន? | WERead agent guide: $5/month |
| 3 | What are the 3 agent levels and prices? | WERead agent guide: $120, $500, $1,000 |
| 4 | ទុនវិនិយោគហាង WEBuy ទំហំតូចប៉ុន្មាន? | WEBuy retail model: $20,000 |
| 5 | How many users did WERead have in Cambodia? | WERead BMC: 3,000 VIP, 45,000 registered |
| 6 | តើហាងកាហ្វេគួរកំណត់តម្លៃទាបជាងប្រេនប៉ុន្មាន%? | Cafe business plan: about 30% |
| 7 | What is the Parking Cafe break-even point? | Parking Cafe: 50 cups per day |
| 8 | What is the capital of France? | **None. The bot must say it does not know.** |

---

## Definition of Done

- [ ] `python check_setup.py` shows all `[OK]`
- [ ] `python rag_core.py index` prints `Indexed 54 chunks`
- [ ] Retrieve gives the right document for the test questions (English and Khmer)
- [ ] `ask()` returns `{"answer", "sources"}` and says "I don't know" for off-topic questions
- [ ] `POST /ask` and `GET /health` work, with CORS
- [ ] No secret in Git (`.env` is ignored)
- [ ] Work is on a branch with a Pull Request
- [ ] README is up to date
- [ ] Ann can explain: what an embedding is, why we use top-K, how we reduce hallucination

---

## Common problems

| Problem | Likely cause | Fix |
|---|---|---|
| `ValueError` about metadata | List or `None` in metadata | Join lists to a string; skip `image_path` |
| Khmer search is random | English-only embedding model | Use `bge-m3` or `multilingual-e5` |
| Model download fails or is slow | 2 GB model, weak internet | Retry, or use the smaller e5-base model |
| Bot invents answers | Prompt too loose | Strengthen "only use context"; add the score threshold |
| Duplicate chunks | Used `add` twice | Use `upsert` |
| `AuthenticationError` | API key missing or wrong in `.env` | Check the variable name; never print the key |
| Browser says CORS error | Frontend address not allowed | Add Pranha's address to `allow_origins` |
| `git push` gives 403 | Ann is not a collaborator | Ask Nakk to add `Ann-Arch-gif` |
| `.env` shows in `git status` | `.gitignore` is missing or late | Fix `.gitignore`, run `git rm --cached .env`, and replace the API key |

---

## How Claude Code should start

Your first message to Ann should be:

1. "I will read your project first." Then do **Step 0** and show the status table.
2. Ask Ann the questions: Is the table correct? Which phase first? Is the data final?
3. Start with the first missing phase. One step, then wait for Ann.

At the end, quiz Ann with 3 questions: What is an embedding? Why use top-K?
How do we reduce hallucination?
