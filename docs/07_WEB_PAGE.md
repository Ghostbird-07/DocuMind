# How the web page talks to the backend

The page at `http://localhost:8000/` is one file, `app/static/index.html`: HTML (structure), CSS (looks) and
JavaScript (behaviour). It has **no special access** to DocuMind — it uses exactly the same public REST API that
Swagger, `curl` and the tests use. Everything below was captured from a real run.

---

## The big picture

```
 YOUR BROWSER (Edge/Chrome)                         DOCKER CONTAINER                     INTERNET
 ┌──────────────────────────┐   HTTP over          ┌───────────────────────────┐
 │ index.html + JavaScript  │   localhost:8000     │ Uvicorn  →  FastAPI        │   HTTPS    ┌──────────┐
 │                          │ ───────────────────► │   ├─ GET  /                │ ─────────► │ Groq LLM │
 │  fetch("/query", {...})  │ ◄─────────────────── │   ├─ GET  /documents       │ ◄───────── │ (cloud)  │
 │  → draws the answer      │   JSON responses     │   ├─ POST /documents       │            └──────────┘
 └──────────────────────────┘                      │   ├─ POST /query  → RAGService (FAISS, MiniLM,
                                                   │   └─ DELETE /documents/{id}       validator)
                                                   └───────────────────────────┘
```

- **Client–server**: the browser is the *client* (asks), the FastAPI app is the *server* (answers).
- **HTTP** (*HyperText Transfer Protocol*): the request/response language of the web. Every exchange is
  one **request** (method + path + headers + optional body) and one **response** (status code + headers + body).
- **localhost:8000**: `localhost` = "this computer"; `8000` = the port Docker forwards into the container
  (`ports: "8000:8000"` in docker-compose.yml).
- The browser **never talks to Groq**. Only the server does — that's why the API key stays safe in `.env` on
  the server and is never sent to the page.

---

## Step 1 — Loading the page: `GET /`

```
GET http://localhost:8000/        → 200 OK   content-type: text/html; charset=utf-8   (9,495 bytes)
```
```python
# app/main.py
@app.get("/", include_in_schema=False)          # include_in_schema=False: hide it from /docs (it's not API)
def home() -> HTMLResponse:
    return HTMLResponse(INDEX_HTML.read_text(encoding="utf-8"))
```
The server just sends the file. The browser parses the HTML, applies the CSS and runs the `<script>` at the
bottom. From now on the **JavaScript drives everything**; the page never reloads.

> **Same origin.** The page came from `http://localhost:8000`, and it calls `http://localhost:8000/query`.
> Same scheme + host + port = same **origin**, so the browser allows the calls with no extra setup. If the
> page were hosted somewhere else (say `localhost:3000`), the browser would block the calls unless the server
> sent **CORS** headers (*Cross-Origin Resource Sharing*). Serving the page from FastAPI avoids that entirely.

## Step 2 — Listing documents: `GET /documents`

As soon as the script runs, `loadDocs()` asks for the document list:
```js
const data = await api("/documents");          // GET is fetch's default method
```
```
GET /documents  → 200 OK   content-type: application/json; charset=utf-8
{"documents":[{"document_id":"d15e6a0091c5a7b6","filename":"employee_handbook.md","num_chunks":3,...}, ...],
 "total_chunks_in_index":14}
```
For each document the script **builds HTML elements** (a checkbox, the name, a delete button) with
`document.createElement` and inserts them — this is "rendering" on the client side.

- **`fetch`**: the browser's built-in function for making HTTP requests from JavaScript.
- **`async` / `await`**: an HTTP request takes time. `await` pauses *this function* until the response arrives
  while the page stays responsive (you can still scroll and type). The old name for this is **AJAX**
  (*Asynchronous JavaScript and XML* — today it's JSON, the name stuck).
- **JSON** (*JavaScript Object Notation*): the text format both sides use — `{"key": "value"}`. JavaScript reads
  it with `resp.json()`; FastAPI writes it from the Pydantic models in `app/schemas.py`.

## Step 3 — Uploading: `POST /documents` (multipart)

```js
const form = new FormData();
for (const f of files) form.append("files", f);   // the field name must match the FastAPI parameter `files`
await api("/documents", { method: "POST", body: form });
```
- A file isn't JSON, so the browser sends **`multipart/form-data`**: the body is split into parts separated by a
  random *boundary* string; each part has its own headers (filename, type) and the raw file bytes.
  The browser writes that header and boundary itself — that's why the code doesn't set `Content-Type`.
- FastAPI reads the parts into `list[UploadFile]`, checks size/type, and `RAGService.ingest` chunks, embeds and
  indexes them. Response: **201 Created** with each file's `document_id` and chunk count.
- Then the script calls `loadDocs()` again so the new file appears in the list.

> This is also why Swagger showed a text box: the page reads the API's **OpenAPI** description to decide which
> input to draw, and only `format: binary` means "draw a file picker". Our page doesn't read OpenAPI — it uses
> a plain `<input type="file">`.

## Step 4 — Asking: `POST /query` (the main one)

What happens when you click **Ask**, in order:

**4a. The browser builds and sends the request**
```js
const body = { question };                          // {"question": "What is the CGPA?"}
if (ids.length) body.document_ids = ids;            // only if you ticked documents
fetch("/query", {
  method: "POST",
  headers: { "Content-Type": "application/json" },  // "the body is JSON"
  body: JSON.stringify(body),                       // JS object → JSON text
});
```
Meanwhile it disables the buttons and shows "thinking…" so you can't double-submit.

**4b. The server does the RAG work** (this is the whole backend you built)
```
Uvicorn receives the bytes → FastAPI matches POST /query → Pydantic validates the JSON into QueryRequest
  (question 3–1000 chars, top_k 1–20 → otherwise 422 before any work is done)
→ RAGService.query():
     retrieve   48 ms   MiniLM embeds the question, FAISS finds the 4 closest chunks
     gate              best score 0.143 < 0.15, but the keyword "cgpa" is in the chunk → in scope
     generate  589 ms   server → Groq over HTTPS: numbered passages + strict prompt → "The CGPA is 7.91 [1]"
     validate 1845 ms   every sentence checked against the passages (topic, numbers, names)
→ QueryResponse → JSON
```
The container log shows the two hops — the server calling Groq, then answering the browser:
```
POST https://api.groq.com/openai/v1/chat/completions "HTTP/1.1 200 OK"     ← server → Groq
"POST /query HTTP/1.1" 200 OK                                               ← server → your browser
```

**4c. The response (real, shortened)**
```json
{
  "question": "What is the CGPA?",
  "answer": "The CGPA is 7.91[1]",
  "status": "answered",
  "sources": [
    {"filename": "resume_acc_done - Anshul Choudhary.pdf", "chunk_index": 0, "score": 0.1432,
     "text": "Anshul Choudhary ... CGPA: 7.91 2022 – 2027 ..."},
    {"filename": "employee_handbook.md", "chunk_index": 2, "score": 0.122, "text": "..."}
  ],
  "grounding": {"score": 1.0, "is_grounded": true, "unsupported_sentences": []},
  "latency_ms": {"retrieval_ms": 48.39, "generation_ms": 588.59, "validation_ms": 1845.32, "total_ms": 2482.69}
}
```

**4d. The browser draws it**
The `show()` function maps fields to the screen: `status` → the coloured badge and its explanation, `answer` →
the big text, `latency_ms` and `grounding.score` → the grey line, each `sources[i]` → a collapsible
`<details>` box labelled `[i+1]` (so `[1]` in the answer matches the first box).

> **Safety detail:** document text is inserted with `textContent`, never `innerHTML`. `textContent` shows text as
> text; `innerHTML` would *run* it as HTML. If someone uploaded a document containing `<script>…</script>`,
> `innerHTML` would execute it in your browser — an **XSS** attack (*Cross-Site Scripting*).

## Step 5 — Errors: same shape every time

Every error from DocuMind has the same JSON shape, so one function handles all of them:
```js
if (!resp.ok) {                                     // resp.ok = status 200–299
  const e = body.error;                             // {"code": "...", "message": "...", "details": {...}}
  throw new Error(e.code + ": " + e.message + (e.details?.reason ? " - " + e.details.reason : ""));
}
```
So you see e.g. `DOCUMENT_NOT_FOUND: Unknown document_ids: ['string']` or
`LLM_UNAVAILABLE: ... Rate limit reached ...` in red, right where the answer would be. This is the payoff of the
**structured error handling** in `app/errors.py`: the client never has to guess what went wrong.

## Step 6 — Delete and baseline
- **delete** → `DELETE /documents/{id}` → **204 No Content** (success, empty body) → reload the list.
- **Ask without documents** → `POST /query/baseline` → same LLM, no passages, no validation — for comparison.

---

## Why this design
- **One API, many clients.** The page, Swagger, PowerShell and the tests all use the same endpoints. Adding the
  page needed **zero** backend logic changes — just one route to serve the file. That's the benefit of keeping
  the logic in `RAGService` and the API stateless and JSON-based.
- **No frontend framework** (React, Vue…) and no build step: ~200 lines of plain JavaScript. Enough for a demo;
  a real product would add a framework once the UI grows.
- **The key never leaves the server.** If the browser called Groq directly, the API key would have to be in the
  page, where anyone could read it (View Source).

## Interview answers
- **"How does your frontend talk to the backend?"** — It's a static HTML page served by FastAPI. JavaScript uses
  `fetch` to call the REST API: `GET /documents` to list, a multipart `POST /documents` to upload, and a JSON
  `POST /query` to ask; it renders the JSON response — answer, status, sources and latency. Same origin, so no
  CORS needed.
- **"Why doesn't the browser call the LLM directly?"** — The API key would be exposed, and the retrieval and
  validation must happen server-side anyway. The browser only ever sees validated answers.
- **"How do you handle errors in the UI?"** — Every error has the same JSON shape `{error: {code, message,
  details}}`, so one function turns any non-2xx response into a readable message.
- **"Any security considerations?"** — Untrusted document text is rendered with `textContent` (no XSS); the
  Groq key stays in the server's `.env`; uploads are size- and type-checked on the server, not just in the browser.
