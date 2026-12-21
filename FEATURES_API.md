# Backend feature handoff

The existing `POST /ask` request still works. All features below are backend APIs;
the frontend needs to connect its chat list, source panel, upload controls and retry
button to these endpoints. Interactive request schemas are available at `/docs`.

## Configuration

```dotenv
APP_DB_PATH=runtime/sokha.sqlite3
ADMIN_API_KEY=replace-with-a-long-random-admin-secret
```

Chat history and managed document drafts live in a local SQLite database, separate
from Chroma. The default `runtime/` directory is ignored by Git. Back up both
databases with the server stopped. Use a persistent local disk in deployment.
Existing JSONL import data and Chroma collections are preserved.

`ADMIN_API_KEY` protects document administration and must stay out of public
frontend bundles. Route administration through the team's protected admin area.
An unset key disables administration. The existing deployment still needs its
normal authentication/rate limits before public paid API access.

## Conversation history

1. `POST /sessions` returns `{ "session_token": "..." }` with status 201.
2. Send that token in `X-Session-Token` for conversation operations and saved asks.
3. `POST /conversations` with `{ "title": "WERead pricing" }` returns a conversation
   with an `id`. An empty object creates a `New chat`, renamed from its first question.
4. Include `conversation_id` and a client-generated UUID `request_id` in `/ask`.

```javascript
const session = await fetch(`${backendUrl}/sessions`, { method: "POST" }).then(r => r.json());
const headers = { "Content-Type": "application/json", "X-Session-Token": session.session_token };
const chat = await fetch(`${backendUrl}/conversations`, {
  method: "POST", headers, body: JSON.stringify({ title: "WERead pricing" })
}).then(r => r.json());

const question = {
  question: "How much is WERead VIP per year?",
  conversation_id: chat.id,
  request_id: crypto.randomUUID()
};
const response = await fetch(`${backendUrl}/ask`, {
  method: "POST", headers, body: JSON.stringify(question)
});
const result = await response.json();
```

Keep the session token private and persist it through the frontend's approved
session-storage mechanism. It is a bearer credential: possession grants access
to that browser session's conversations. Tokens are hashed in the database.
This feature does not add user accounts or cross-device account synchronization.

| Endpoint | Behavior |
|---|---|
| `GET /conversations?limit=50&offset=0` | List only this session's chats |
| `GET /conversations/{id}?limit=100&offset=0` | Chat details, paginated turns, total count |
| `PATCH /conversations/{id}` | Rename with `{ "title": "..." }` |
| `DELETE /conversations/{id}` | Delete chat and its saved turns; returns 204 |

Conversation IDs and request IDs are UUIDs. IDs belonging to a different session
return 404. A saved turn includes the original `question`, `request_id`, `status`,
`response`, `error`, and timestamp. Responses retain source passage snapshots.

Plain `/ask` requests without `conversation_id` remain stateless and do not need
a session token. Saved responses add `conversation_id` and `message_id` to the
existing `answer` and `sources` fields.

## Follow-up questions

Saved asks use up to three recent successful turns. Short references such as
"What about monthly?" add the previous question and document titles to retrieval.
The answer generator sees bounded conversation history separately from current
document evidence. Previous assistant answers are never treated as factual sources.

This first release uses conservative reference detection rather than a second
paid query-rewriting call. Complex or ambiguous references may need the user to
name the business/document. Start a new conversation when changing topics.
English and Khmer greetings work without calling retrieval or Gemini, including
when the document model is unavailable.

## Retry behavior

HTTP errors retain `detail` and include a machine-readable `code` and `retryable`.
Saved-ask errors also identify the conversation, message, and `chat_request_id`.
Validation errors return a list of field errors in `detail`.

```json
{
  "detail": "The assistant is busy. Please retry shortly.",
  "code": "temporarily_unavailable",
  "retryable": true,
  "conversation_id": "...",
  "message_id": "...",
  "chat_request_id": "..."
}
```

Preserve the question on failure. Retrying sends exactly the same question,
options, conversation ID and request ID. Failed turns are retried in place;
completed request IDs return the saved answer without another provider call.
Reusing an ID for different content returns 409. Respect `Retry-After` when sent.
Do not automatically loop on errors; provider configuration failures are marked
non-retryable. After correcting configuration, an explicit retry can reuse the ID.

Only one question may be pending per conversation. A parallel turn returns 409.
Interrupted pending turns can be reclaimed using the same request ID after five
minutes. Attempt timestamps prevent an older worker from overwriting a retry.
Deleting a conversation while a request runs prevents its answer from being saved.
`X-Request-ID` remains the independent server diagnostic ID.

## Sources and document filters

Each generated source now includes `source_url`, such as `/sources/vip_chunk_001?sha256=...`.
Use `${backendUrl}${source.source_url}` to load the passage for a source panel.
`GET /sources/{chunk_id}` returns title, section, text and pages when available.
It is a JSON endpoint; the frontend renders the source panel and clickable markers.

Saved chat responses preserve cited text. The URL's text hash detects changed
passages and returns 410 instead of showing newer text as evidence for an older
answer. A removed source returns 404. Display the saved passage in either case.

`GET /documents?limit=50&offset=0` lists titles and chunk counts in the active index.
To search only selected documents, add:

```json
{"question":"What is the price?","document_titles":["WERead Business Plan (English)"]}
```

Titles must exactly match the catalog. Up to five can be selected. The filter is
applied in Chroma before results are selected, including for follow-ups.

## Managed documents

Every endpoint under `/admin/documents` requires `X-Admin-Key`.

| Endpoint | Behavior |
|---|---|
| `GET /admin/documents` | Paginated managed-document status list |
| `POST /admin/documents` | Create a draft with `title`, `text`, optional `section` |
| `GET /admin/documents/{id}` | Read draft text and status |
| `PUT /admin/documents/{id}` | Replace draft text/title/section; increments revision |
| `DELETE /admin/documents/{id}` | Stage removal; returns 202 |
| `POST /admin/documents/publish` | Build and activate all staged changes |
| `POST /admin/documents/upload?filename=guide.txt&title=Guide` | Upload raw UTF-8 text bytes |

Uploads accept `.txt` and `.md`, at most 800000 bytes and 200000 text characters.
Send raw file bytes with `Content-Type: text/plain; charset=utf-8`; do not send a
multipart form. JSON document creation uses the same character limit. PDF, Word,
image uploads and OCR are not supported in this release.

Drafts have status `pending`, `indexed`, `delete_pending` or `deleted`. A failed
publish attaches an `error` while preserving the intended state. Saving clears
the error and increments the revision. Changes affect answers only after publish.
Publishing is synchronous and may take time; poll the status list if needed.
An edit made during publishing remains pending for the next publish.

Existing imported documents remain in the index and are maintained through their
existing import workflow. This API manages newly created/uploaded documents; it
does not convert the existing imported corpus into editable drafts. Use distinct
titles to avoid mixing old and new versions of the same document.

Publishing uses the safe index replacement mechanism. Failed builds preserve the
previous index. Deletion is applied when the replacement becomes active; historical
Chroma versions and saved chat passages remain until a maintenance cleanup. CLI
`python rag_core.py index` includes managed documents too. CLI rollback changes
the active index without rewriting managed drafts; publishing re-applies drafts.
If the server started without a ready embedding model/index, restart after fixing
the runtime and publishing. Document publishing still needs working embeddings.

## Verification limits

Automated tests use isolated SQLite files, real temporary Chroma collections,
fake embeddings, and mocked generation. The known local Windows Application
Control block still prevents live embedding verification. Live Gemini and the
deployed frontend must be checked in the team's configured environment.

API patterns follow [FastAPI request bodies](https://fastapi.tiangolo.com/tutorial/body/).
Database transactions use the standard [Python sqlite3 API](https://docs.python.org/3.12/library/sqlite3.html).
