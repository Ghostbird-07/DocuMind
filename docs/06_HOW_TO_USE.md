# How to use DocuMind

Every command below was tested in **Windows PowerShell 5.1** against the running container.
Run them from the `DocuMind` folder.

> **PowerShell gotcha:** in Windows PowerShell, `curl` is an alias for `Invoke-WebRequest`, a different tool.
> Always type **`curl.exe`**. For JSON requests, PowerShell's own `Invoke-RestMethod` is easiest.

---

## 1. Start and stop

| Task | Command |
|---|---|
| Start (first time, or after code changes) | `docker compose up -d --build` |
| Start (normal) | `docker compose up -d` |
| Is it running? | `docker ps` → look for `(healthy)` |
| Watch the logs | `docker compose logs -f` (Ctrl+C to stop watching) |
| Stop (documents are kept) | `docker compose down` |
| Stop **and delete all uploaded documents** | `docker compose down -v` |

- Docker Desktop must be running (whale icon in the system tray). If `docker` is "not recognized", open a **new** terminal.
- After startup the model takes ~10–30 s to load; until then requests fail and `docker ps` shows `health: starting`.

---

## 2. The easiest way: the DocuMind page

Open **http://localhost:8000/** — a plain HTML + JavaScript page (`app/static/index.html`) that calls the same API:
1. **Choose Files** → **Upload**. Your documents appear in the list.
2. Type a question → **Ask** (or Ctrl+Enter). The answer appears with a coloured status, timings, and the
   source passages it used (click one to read it). `[1]` in the answer = source [1].
3. Optional: tick documents to search only those; **Ask without documents (baseline)** shows what the same LLM
   says with no documents — often a confident guess.

## 2b. The developer way: Swagger UI

Open **http://localhost:8000/docs**. Every endpoint is listed with its schema. For each one:
**click it → "Try it out" → fill in → "Execute"** — you see the real request, the response and its status code.

1. **`POST /documents`** → **Try it out** → **Choose File** → pick your PDF/TXT/MD → **Execute**.
   For several files at once, click **Add string item** (Swagger's wording - it adds another file slot) for each extra file.
   Copy the `document_id` values from the response if you want to target specific documents later.
2. **`POST /query`** → **replace the whole pre-filled JSON body** with:
   ```json
   {"question": "How long is the TrolleyX warranty?"}
   ```
   ⚠️ Swagger pre-fills `"top_k": 1` and `"document_ids": ["string"]`. If you only change the question, you get a
   404 `DOCUMENT_NOT_FOUND` (there is no document called "string") — delete those lines or use real values.
   Optional fields: `"top_k": 6` (how many chunks to retrieve, 1–20) and
   `"document_ids": ["4ab129c2c3685578"]` (only search these documents — ids from `GET /documents`).
3. **`GET /documents`** → see what's indexed. **`DELETE /documents/{document_id}`** → remove one.
4. **`POST /query/baseline`** → the same question to the same LLM **without** your documents — try it to see
   hallucination with your own eyes.

---

## 3. From PowerShell

```powershell
# Upload one or more files (use your own paths)
curl.exe -F "files=@C:\Users\anshu\Documents\notes.pdf" -F "files=@data\sample_docs\employee_handbook.md" http://localhost:8000/documents

# List documents
(Invoke-RestMethod http://localhost:8000/documents).documents | Format-Table filename, num_chunks, document_id

# Ask a question
$body = @{ question = "How many days of paid annual leave do employees get?" } | ConvertTo-Json
$r = Invoke-RestMethod -Uri http://localhost:8000/query -Method Post -ContentType "application/json" -Body $body
$r.answer
$r.status
$r.sources | Format-Table filename, chunk_index, score

# Ask only within certain documents
$body = @{ question = "What is the warranty?"; document_ids = @("4ab129c2c3685578") } | ConvertTo-Json
Invoke-RestMethod -Uri http://localhost:8000/query -Method Post -ContentType "application/json" -Body $body

# Compare with the no-retrieval baseline
$body = @{ question = "What is the TrolleyX warranty?" } | ConvertTo-Json
(Invoke-RestMethod -Uri http://localhost:8000/query/baseline -Method Post -ContentType "application/json" -Body $body).answer

# Delete a document (id from the list command)
Invoke-RestMethod -Method Delete http://localhost:8000/documents/4ab129c2c3685578

# Health / what's loaded
Invoke-RestMethod http://localhost:8000/health
```

---

## 4. Reading a `/query` response

| Field | Meaning |
|---|---|
| `answer` | The text to show the user. Numbers like `[1]` cite `sources[0]`, `[2]` → `sources[1]`, … |
| `status` | `answered` — grounded answer. `no_relevant_context` — your documents don't cover it (LLM refused or was never called). `ungrounded` — the LLM's draft failed validation, so it was **not** served; read the sources instead. |
| `sources` | The retrieved chunks: `filename`, `chunk_index`, `score` (cosine similarity 0–1, higher = closer), `text` |
| `grounding` | `score` = fraction of answer sentences supported; `unsupported_sentences` = what failed the check |
| `latency_ms` | Time per stage: `retrieval_ms`, `generation_ms` (the LLM, usually the biggest), `validation_ms`, `total_ms` |

Errors always look like `{"error": {"code": "...", "message": "...", "details": {...}}}`:

| HTTP | `code` | What to do |
|---|---|---|
| 409 | `INDEX_EMPTY` | Upload a document first |
| 413 | `FILE_TOO_LARGE` | Max 20 MB per file (`MAX_UPLOAD_MB` in `.env`) |
| 415 | `UNSUPPORTED_FILE_TYPE` | Only .pdf, .txt, .md |
| 422 | `EMPTY_DOCUMENT` | No text could be extracted — usually a **scanned PDF** (images of text); needs OCR first |
| 422 | `VALIDATION_ERROR` | Bad request body — `details.errors` names the field |
| 404 | `DOCUMENT_NOT_FOUND` | Wrong `document_id` (delete) or unknown `document_ids` (query) — `details` lists them |
| 503 | `LLM_UNAVAILABLE` | Groq problem: bad/rotated key, retired model, rate limit, no internet — see `details.reason` |

---

## 5. Tips for your own documents
- Uploading the same file twice is harmless — the id is a hash of the content, so nothing is duplicated.
- Ask specific questions ("What is the notice period for resignation?") rather than "summarise everything" —
  RAG retrieves a few chunks, it doesn't read the whole document at once.
- If an answer seems incomplete, try `"top_k": 8` to give the LLM more chunks.
- Remember: question text and retrieved passages are sent to Groq's API. Don't upload anything confidential.

---

## 6. Changing settings
Edit `.env` (see `.env.example` for every option), then recreate the container so it reads the new values:
```powershell
docker compose up -d --force-recreate
```
Useful ones: `GROQ_MODEL` (list at console.groq.com/docs/models), `TOP_K`, `MIN_RELEVANCE`, `LLM_PROVIDER=extractive`
(no API key needed — answers are copied source sentences).

### Rotating the Groq API key
1. console.groq.com/keys → delete the old key → **Create API Key** → copy it.
2. In `.env`, replace the value after `GROQ_API_KEY=`.
3. `docker compose up -d --force-recreate`
4. Check: ask any question — a 503 with `"invalid_api_key"` in `details.reason` means the key is wrong.

---

## 7. Developer mode (no Docker)
```powershell
.\.venv\Scripts\Activate.ps1                          # activate the virtual environment
uvicorn app.main:app --reload --port 8001             # auto-restarts when you edit code; 8001 avoids the container's 8000
pytest                                                # 54 unit tests, ~1 s
ruff check .                                          # lint
python -m scripts.evaluate                            # hallucination evaluation (uses Groq, ~1-2 min)
python -m scripts.benchmark --docs 1000               # retrieval speed at 1,000 documents
```
If `Activate.ps1` is blocked by "running scripts is disabled", run once:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

---

## 8. Troubleshooting
| Symptom | Cause / fix |
|---|---|
| `docker: not recognized` | Open a new terminal; make sure Docker Desktop is running |
| `failed to connect to the docker API` | Docker Desktop isn't started — open it and wait for "Engine running" |
| `port is already allocated` / 8000 in use | Something else uses port 8000 — stop it, or change `"8000:8000"` to `"8080:8000"` in `docker-compose.yml` |
| Requests fail right after start | Model still loading — wait for `(healthy)` in `docker ps` |
| Every query returns 503 | Check `details.reason`: invalid key, retired model (`model_not_found`), or rate limit — the free tier allows 200,000 tokens/day (a full `scripts.evaluate` run uses a lot), so wait |
| Strange characters like `donâ€™t` | Fixed in the server (it now sends `charset=utf-8`); rebuild with `docker compose up -d --build` |
| Want a clean slate | `docker compose down -v` deletes the index volume |
