# DocuMind — Step-by-step build walkthrough

This explains **every file in the order it was built**, *why* it exists and *how* it works.
Unknown words? → [01_GLOSSARY.md](01_GLOSSARY.md).

---

## The whole system in one picture

```
                         ┌──────────────── INGESTION (once per document) ────────────────┐
  PDF / TXT / MD ──► loaders.py ──► chunking.py ──► embeddings.py ──► vectorstore.py (FAISS) ──► disk
                    (bytes→text)   (text→chunks)   (chunk→384-d vector)  (store + index)

                         ┌──────────────── QUERY (every question) ─────────────────────────┐
  question ──► embed ──► FAISS top-k ──► relevance gate ──► LLM (grounded prompt) ──► grounding check ──► answer
                                         (score < 0.15?        (Groq gpt-oss-120b)     (each sentence vs     + sources
                                          → refuse, no LLM)                            the passages)         + latency
```

Everything is orchestrated by `app/rag.py` (`RAGService`) and exposed over HTTP by `app/main.py` (FastAPI).

---

## Step 1 — Environment setup

| What we did | Why |
|---|---|
| Created `DocuMind/` and ran `git init -b main` | Version control from the first line; `main` is GitHub's default branch name |
| `python -m venv .venv` | Isolated Python environment just for this project |
| `pip install fastapi uvicorn[standard] pydantic-settings python-multipart langchain-core langchain-community langchain-text-splitters langchain-huggingface langchain-groq faiss-cpu sentence-transformers pypdf pytest httpx ruff` | See table below |

| Package | Role |
|---|---|
| `fastapi` | web framework (endpoints, validation, OpenAPI) |
| `uvicorn[standard]` | the ASGI server that runs FastAPI; `[standard]` adds faster extras |
| `pydantic-settings` | typed config from env vars / `.env` |
| `python-multipart` | needed by FastAPI to parse file uploads |
| `langchain-core` | base interfaces: Document, Embeddings, prompts, Runnables |
| `langchain-text-splitters` | RecursiveCharacterTextSplitter |
| `langchain-huggingface` | HuggingFaceEmbeddings wrapper around Sentence-Transformers |
| `langchain-groq` | ChatGroq LLM client |
| `langchain-community` | community integrations (kept for optional extras) |
| `faiss-cpu` | vector similarity search (CPU build) |
| `sentence-transformers` | runs the MiniLM embedding model (pulls in PyTorch) |
| `pypdf` | extracts text from PDFs |
| `pytest`, `httpx` | tests; `httpx` powers FastAPI's TestClient |
| `ruff` | linter |

---

## Step 2 — Configuration & contracts (the foundation)

### `app/config.py` — all settings in one place
- `class Settings(BaseSettings)` — each field is a setting with a **type** and **default**.
  `pydantic-settings` fills it from environment variables (case-insensitive: `CHUNK_SIZE` → `chunk_size`), then `.env`, then defaults.
- `Field(800, ge=100, le=4000)` — validation: *greater-or-equal* 100, *less-or-equal* 4000. A bad value crashes at
  startup with a clear message instead of misbehaving later ("fail fast").
- `@lru_cache` on `get_settings()` — **LRU** = *Least Recently Used* cache; here it simply means "build Settings once, reuse it".

**Key settings and why these values**
| Setting | Default | Reason |
|---|---|---|
| `chunk_size` | 800 chars | ≈150–200 tokens: specific enough to match a question, long enough to keep a full thought |
| `chunk_overlap` | 120 | ~15% overlap so boundary sentences aren't lost |
| `embedding_model` | all-MiniLM-L6-v2 | fast on CPU, 384-d, standard baseline |
| `top_k` | 4 | enough context without flooding the prompt |
| `min_relevance` | 0.15 | below this the question is clearly off-topic → refuse (measured: off-topic ≤ 0.11, on-topic ≥ 0.22) |
| `temperature` | 0.0 | deterministic, factual answers |
| `support_threshold` | 0.55 | an answer sentence needs ≥0.55 similarity to some evidence |
| `min_grounding_score` | 0.6 | ≥60% of answer sentences must be supported, else reject |

🎤 *Interview Q: "How did you pick these thresholds?"* → They're sensible starting points for MiniLM cosine scores;
they're configurable via env vars precisely so they can be tuned against the evaluation set (`scripts/evaluate.py`).

### `app/errors.py` — structured error handling
- `DocuMindError(Exception)` — base class with `status_code`, `code`, `message`, `details`.
- One subclass per expected failure: `UnsupportedFileTypeError` (415), `FileTooLargeError` (413),
  `EmptyDocumentError` (422), `DocumentNotFoundError` (404), `IndexEmptyError` (409), `LLMUnavailableError` (503).
- `register_error_handlers(app)` installs three **exception handlers**:
  1. `DocuMindError` → its own status + `{"error": {...}}` body.
  2. `RequestValidationError` (raised by FastAPI when Pydantic validation fails) → reshaped into the same format,
     listing each bad field: `{"field": "body.top_k", "message": "Input should be greater than or equal to 1"}`.
  3. Any other `Exception` → logged with full traceback **on the server**, client only sees a generic 500.
     (Never leak stack traces — they reveal internals to attackers.)

🎤 *Why a custom exception hierarchy?* The business logic (`rag.py`) raises meaningful errors without knowing anything
about HTTP; the HTTP layer maps them to status codes in one place. **Separation of concerns.**

### `app/schemas.py` — the API contract (Pydantic models)
- `QueryRequest`: `question: str` with `min_length=3, max_length=1000`; `top_k` between 1 and 20; optional `document_ids` filter.
- `QueryResponse`: `answer`, `status` (`answered` / `no_relevant_context` / `ungrounded`), `sources` (each with score
  and text — so the user can verify), `grounding` report, `latency_ms` per stage.
- FastAPI uses these classes to **validate input**, **serialise output** and **generate the OpenAPI docs**.
  One definition → three jobs, so docs can never drift from code.

---

## Step 3 — Ingestion pipeline

### `app/ingestion/loaders.py` — file bytes → text
- `LOADERS = {".txt": ..., ".md": ..., ".pdf": ...}` — a **registry** (dictionary of handlers).
  Adding `.docx` = write one function + add one entry. This is the **Open/Closed Principle**: open for extension,
  closed for modification.
- `_load_text`: try UTF-8, fall back to Latin-1 (which can decode any byte, so it never crashes).
- `_load_pdf`: `PdfReader(io.BytesIO(data))` — `BytesIO` wraps bytes as an in-memory file, so we never write uploads to disk.
- `_clean`: regex (regular expression) whitespace normalisation — PDFs produce ragged spacing.
- Raises `UnsupportedFileTypeError` / `EmptyDocumentError` (e.g. a scanned PDF with no text layer).
- Returns a LangChain `Document(page_content=text, metadata={document_id, filename})`.

### `app/ingestion/chunking.py` — text → overlapping chunks
- Wraps `RecursiveCharacterTextSplitter` with separators `["\n\n", "\n", ". ", " ", ""]` (paragraph → line → sentence → word → character).
- Validates `chunk_overlap < chunk_size` (otherwise the splitter would never move forward).
- Adds `chunk_index` to each chunk's metadata → citations like "chunk 3 of handbook.md".

🎤 *Trade-off question: "Why not bigger/smaller chunks?"* Smaller = more precise matches but less context per chunk
and more vectors; bigger = more context but the vector becomes a blurry average of several topics and wastes prompt tokens.

### `app/embeddings.py` — chunk → vector
- `build_embeddings()` returns LangChain's `HuggingFaceEmbeddings` with `normalize_embeddings=True` (unit-length vectors) and `batch_size=64`
  (embeds 64 chunks per forward pass — much faster than one by one).
- Imported **lazily** (inside the function) because importing PyTorch takes seconds; tests that use a fake model never pay that.

### `app/vectorstore.py` — our FAISS vector store (most important file to understand!)
State it keeps:
- `self._index` — FAISS `IndexIDMap2(IndexFlatIP(384))`: stores id → vector, scores by inner product.
- `self._chunks` — Python dict id → `Document` (FAISS stores only numbers, not text).
- `self._next_id` — next free integer id (never reused, even after deletes/reloads).
- `self._lock` — `threading.RLock` so concurrent uploads can't corrupt the index.

Methods:
- `add(chunks)`: embed all texts → `np.float32` matrix → `faiss.normalize_L2` → `add_with_ids` → remember chunk text by id.
- `search(query, k, document_ids)`: embed query → `index.search(vec, k)` returns two arrays: **scores** and **ids**
  (FAISS pads with `-1` if fewer than k exist) → map ids back to chunks. With a document filter we search *all* vectors
  and filter afterwards (with an exact Flat index this costs the same).
- `delete_document(id)`: find that document's chunk ids → `index.remove_ids(...)` → drop from dict.
- `save(dir)` / `load(dir)`: `faiss.write_index` writes the vectors to `index.faiss`; chunk texts + metadata go to `chunks.json`.
  So restarting the server (or the Docker container, with a volume) doesn't re-embed everything.

🎤 *"Why normalise, then use inner product?"* For unit vectors, `A·B = cos(θ)`. So `IndexFlatIP` returns cosine
similarity directly, which is the standard metric for sentence embeddings and gives an interpretable 0–1-ish score
we can threshold.

🎤 *"Why your own wrapper instead of LangChain's FAISS class?"* Full control and transparency: deletion by document,
explicit scores, thread-safety, and I can explain every line. It still uses LangChain's `Embeddings` and `Document` interfaces.

---

## Step 4 — Generation & anti-hallucination

### `app/generation/prompts.py`
- `GROUNDED_PROMPT` (system rules + `Context passages:\n{context}\n\nQuestion: {question}`):
  1. use ONLY the passages, 2. cite `[n]`, 3. don't invent names/numbers/dates,
  4. if not in passages reply **exactly** `"I don't know based on the provided documents."`, 5. max 5 sentences.
  Giving the model an explicit, exact "way out" measurably reduces made-up answers, and the exact string lets code detect refusals.
- `BASELINE_PROMPT`: same model, no context (still allowed to say "I don't know" so the comparison is fair).
- `format_context()`: numbers passages `[1] ... [2] ...` so citations map to sources.

### `app/generation/llm.py`
- `AnswerGenerator` — a **Protocol** (Python's "interface"): anything with `name` and `generate(question, passages)`.
- `LLMGenerator` — builds two **LCEL** chains: `GROUNDED_PROMPT | llm | StrOutputParser()` and the baseline one.
  Wraps any failure (network, rate-limit, bad key) into `LLMUnavailableError` → HTTP 503.
- `ExtractiveGenerator` — offline mode: splits passages into sentences, embeds them, returns the top-3 most similar
  to the question (cosine via NumPy), with `[n]` citations. No API key needed.
- `build_generator(settings)` — a **factory function**: picks Groq if a key exists, otherwise falls back to extractive
  (with a warning) so the service always starts.

### `app/generation/grounding.py` — post-generation validation (your resume's key claim)
Algorithm for `validate(answer, passages)`:
1. Strip `[n]` citations, split the answer into sentences; skip fragments < 3 words.
2. If it's a refusal → grounded (refusing is never a hallucination).
3. **Evidence** = the passages + every sentence inside them (sentence-level matching catches paraphrases a whole-passage vector would dilute).
4. Embed answer sentences and evidence, L2-normalise, compute the similarity matrix `ans @ evidence.T`, take each row's max = best support per answer sentence.
5. A sentence is **unsupported** if ANY of these fails:
   - **a) topic check**: best similarity < `support_threshold` (0.55);
   - **b) number check**: it contains a number not found in the sources (embeddings barely distinguish "1889" from "1925");
   - **c) entity check**: it contains a mid-sentence capitalised word (a *named entity*: person, company, place) that
     never appears in the sources. This is a cheap stand-in for **NER — Named Entity Recognition**.
6. `score = 1 - unsupported/total`; `is_grounded = score >= min_grounding_score`.

Source passages are split with `passage_sentences()`, which is **paragraph-aware**: blank line = paragraph break,
Markdown heading lines are dropped, single line-breaks (hard wraps from PDFs/text files) are re-joined with spaces,
and only then the text is split at `. ! ?`.

#### 🔎 Story: how real-model testing found a weakness (great interview answer)
Unit tests use a fake embedding, so after they passed I ran a smoke test with the **real** MiniLM model:

| Answer checked against the TrolleyX manual | Before | After |
|---|---|---|
| "The TrolleyX can carry up to 180 kg" (true) | ✅ grounded | ✅ grounded |
| "…carry up to **250** kg" (wrong number) | ❌ caught (number check) | ❌ caught |
| "TrolleyX was designed by **Elon Musk at Tesla in California**" | ✅ **wrongly grounded!** | ❌ caught (entity check) |

Why it slipped: **embeddings measure topic, not truth.** The sentence is about TrolleyX's design, so it's close to
the manual's intro (similarity > 0.55). Fix: the exact-match entity check (c). A unit test
(`test_invented_name_is_caught`) now locks this in. The same smoke test also showed hard-wrapped lines were
cutting sentences in half → `passage_sentences()`.

🎤 *"Embedding similarity alone can't validate facts — it's topical. So I combined it with exact checks for the
two most common hallucination types: invented numbers and invented names. The next step would be an NLI model."*

#### 🐞 Bugs the tests caught during development
1. `JSONResponse(status_code, body)` — Starlette's signature is `JSONResponse(content, status_code)`, so a dict was
   used as the status code → 8 API tests failed. Fixed by using **keyword arguments**, which can't be misordered.
2. A test written as `assert validator.validate(...)` — always true (any object is "truthy"), so it could never fail.
   Fixed to assert `.is_grounded`. Lesson: *a test that can't fail is worse than no test.*
3. `index_dir: Path` couldn't be `None` → made it `Path | None` so the evaluation can run with an in-memory index.
4. **CI caught a Docker-only failure.** Tests passed on GitHub's runner, but `docker build` failed:
   `pip install torch --index-url https://download.pytorch.org/whl/cpu` — `--index-url` *replaces* PyPI, so torch's
   dependency `typing_extensions` came from PyTorch's server, which only had a source archive (`.tar.gz`, no prebuilt
   **wheel** `.whl`). Building it needed `flit_core`, which that server doesn't have → error.
   The test job passed only because its Python already had `typing_extensions` installed — the clean image didn't.
   Fix: add `--extra-index-url https://pypi.org/simple` and pin `torch==2.14.1` (which still resolves to `2.14.1+cpu`
   under **PEP 440** — *Python Enhancement Proposal 440*, the version-numbering rules).
   🎤 Lesson: *clean, reproducible builds (Docker + CI) catch problems a developer's machine hides.*
5. **Retired model.** Groq retired Llama 3.3 70B → API **404 `model_not_found`** (not 401, so the key was fine).
   Listed available models via the API, switched `GROQ_MODEL` to `openai/gpt-oss-120b` — a config change, no code.
   Meanwhile the error handling worked: the failure surfaced as `LLMUnavailableError` → HTTP 503, not a crash.
6. **Mojibake in PowerShell.** `I’m sorry` showed up as `Iâ€™m sorry` in Windows PowerShell 5.1. The server sent
   correct UTF-8, but the header said only `application/json`, so PowerShell guessed ISO-8859-1. Fix: a
   `UTF8JSONResponse` class (`application/json; charset=utf-8`) as FastAPI's `default_response_class` and in the
   error handlers, plus a test on the header. Lesson: *be explicit about encodings at every boundary.*
7. **A real resume broke it — 0 of 7 answerable questions answered.** The sample documents are prose; a resume is
   terse bullet lists. Two separate causes, both found by *measuring* instead of guessing:
   - **Relevance gate too high.** Resume questions scored 0.22–0.47 (vs ≥ 0.44 on the samples), so "What is the
     CGPA?" (0.235) was refused before the LLM ever saw it. Worse, the answerable and unanswerable questions
     *overlapped* ("JEE rank", not in the resume, scored 0.219) — **no threshold can separate them**. But clearly
     off-topic questions ("capital of France?") scored ≤ 0.11. So the gate's real job is only to block off-topic
     questions: lowered 0.30 → **0.15**, and "on-topic but not covered" is left to the LLM + validator. On the
     sample eval the gate had never fired (lowest score 0.44), so those results could not change — confirmed by
     re-running: still 0% hallucination, 100% accuracy, 6/6 refusals.
   - **Validator false positives.** Correct answers ("He knows Python, C++, SQL, Bash, and XML") failed the
     topic check (cosine 0.48 < 0.55) although numbers and names all matched. Cause: evidence was split into
     sentences at `. ! ?`, and a resume has almost no full stops, so each "sentence" was a whole 700-character
     chunk. Fix: also use each **line** as evidence (`passage_lines`). Same answer vs the line
     "Languages: Python, C++, SQL, Bash, XML": **0.73**. Invented control sentences stayed low (0.22–0.32), and
     the number and name checks are unchanged. A regression test fails on the old code and passes on the new.
   - **Result: 1/9 → 8/9** on the resume (7 answerable + 2 traps; both traps still refused). The one remaining
     miss — "How many DSA problems?" — scored 0.523 vs 0.55: a borderline *false refusal*. I did **not** lower the
     threshold to pass it — tuning a safety threshold to one example is overfitting; the validator fails safe
     (withholds the answer, shows the sources).
   - **Round 2 — the user typed just "What is the CGPA?"** and got "I don't know", with `sources: []`. Again two
     causes:
     - **Swagger pre-fills `"document_ids": ["string"]`** → "search only document *string*" → nothing searched →
       a silent refusal. Unknown ids are now a **404 `DOCUMENT_NOT_FOUND`** naming the bad ids. *A wrong input
       must produce an error, never a plausible-looking answer.*
     - **Acronyms embed poorly.** The CGPA chunk was ranked **#1 of 14**, but its absolute score was 0.143 < 0.15.
       Embeddings know little about rare tokens (acronyms, names, IDs) — exactly what keyword search is good at.
       **Keyword rescue:** if a content word of the question (stopwords and bare numbers ignored) literally occurs
       in the retrieved chunks, the question is in scope. Measured: on-topic 10/10 pass (even "CGPA?" and
       "EYSIP?"), off-topic 8/10 still blocked — the 2 that slip through ("speed of light", "recommend a movie")
       reach the LLM, which refuses them. The gate is a cost-saver; the prompt + validator are the safety layer.
     - Then the **validator** blocked the correct "The CGPA is 7.91." (0.49): the source line packs degree, CGPA and
       dates together. **Clauses** (lines split at `; , |`) became extra evidence: 0.79 — and it also fixed the
       DSA miss (0.52 → 0.63). Invented controls stayed ≤ 0.48, and "CGPA of 9.5" is caught by the number check.
   - **Final: 9/9** on the resume; sample eval unchanged (0% hallucination, 100% accuracy, 6/6 refusals).
     Every fix has a regression test that fails on the old code.
   - Side effect worth knowing: three full evaluation runs in one day used up Groq's free **200,000 tokens/day**;
     the next query got HTTP 429 → our structured **503 `LLM_UNAVAILABLE`** with the reason — no crash.
   Lesson: *test on the documents users will actually upload, not just the ones you wrote.*
8. **Swagger UI showed a text box instead of a file picker.** FastAPI emits OpenAPI 3.1, which marks files with
   `contentMediaType`, but Swagger UI only draws "Choose File" for the older `format: binary`. Fix: override
   the `files` item schema with `json_schema_extra`, plus a test on `/openapi.json`.

#### 📊 Story: the evaluation was measuring wrong (and how I caught it)
First run: baseline 81% hallucination, raw RAG 33%, validated RAG 14%. Suspicious — the live test had just answered
"180 kg" correctly. Reading `eval_results/results.json` showed **every "hallucinated" RAG answer was actually correct**:
| gpt-oss wrote | Unicode | What broke |
|---|---|---|
| `180 kg` | U+202F narrow no-break space | scorer searched for `"180 kg"` |
| `【1】` | U+3010/U+3011 CJK brackets | citation not stripped → the "1" counted as an **invented number** → validator rejected true answers |
| `3691‑4` | U+2011 non-breaking hyphen | didn't match `3691-4` |
Fix: `normalize_llm_text()` runs on every LLM response at the boundary — **NFKC** Unicode normalisation (*Normalization
Form KC*, folds look-alike "compatibility" characters to plain ones), `【n】`→`[n]`, non-breaking hyphens → `-`.
Unit tests now use the exact strings the real model produced. Result: raw and validated RAG both 0% hallucination.

Second finding: validated RAG refused "In which month are salary revisions decided?" while raw RAG answered it. The
answer chunk scored **0.299**, just under the 0.30 threshold, and the gate was also *filtering each chunk*. The gate's
purpose is detecting **out-of-scope questions**, so it now checks only the **best** score; if that passes, the LLM gets
all top-k chunks (the grounding check still guards weak context). Final: baseline 76–81%, DocuMind 0%, 100% accuracy.

🎤 *"I don't trust a metric until I've read the raw outputs. My first numbers were wrong because of Unicode formatting,
not the model. I also changed one design decision after seeing the eval, so I'm explicit that the 21-question set is a
sanity check — a held-out set is the next step."*

🎤 *"Limitations?"* It's a heuristic: a sentence can be topically similar yet wrong (e.g. negation "is not"). The stricter
upgrade is an **NLI** (natural language inference) cross-encoder checking entailment — slower but more precise.
Knowing this limitation is exactly the "judgement on AI limitations" on the resume.

### `app/rag.py` — the orchestrator (`RAGService`)
Constructor receives all components (**dependency injection**) and loads a saved index if one exists.

`ingest(filename, data)`:
1. `document_id = sha256(data)[:16]` → same file = same id → re-uploading is a no-op (**idempotent**).
2. load → chunk → `store.add` → `save` to disk.

`query(question, top_k, document_ids)` — 4 stages, each timed with `time.perf_counter()`:
1. **Retrieve** top-k chunks.
2. **Relevance gate**: if the **best** chunk's score < `min_relevance` (0.15) → status `no_relevant_context`, *LLM never
   called*. Otherwise all top-k chunks go forward (a lower-ranked chunk can still hold the answer).
3. **Generate** from those passages.
4. **Validate**: refusal → `no_relevant_context`; grounded → `answered`; otherwise → `ungrounded` and the answer text is
   **replaced** by a safe message (the user still gets the sources). This is "applying judgement before serving results".

Response includes `latency_ms = {retrieval_ms, generation_ms, validation_ms, total_ms}` — observability built in.

---

## Step 5 — HTTP layer: `app/main.py`

- `create_app(service=None, settings=None)` — an **application factory**. Tests call it with a fake service;
  production (`app = create_app()` at the bottom) builds the real one.
- `lifespan` — loads the heavy model **once at startup** and stores the service on `app.state.rag`.
- Endpoints (all are plain `def`, so FastAPI runs them in its thread pool — right for CPU-bound embedding work):

| Method & path | Does | Success code |
|---|---|---|
| `GET /health` | liveness + what's loaded (used by Docker HEALTHCHECK) | 200 |
| `POST /documents` | upload 1+ files (multipart), size-checked, ingested | 201 |
| `GET /documents` | list indexed documents | 200 |
| `DELETE /documents/{document_id}` | remove a document's chunks | 204 |
| `POST /query` | full RAG pipeline | 200 |
| `POST /query/baseline` | same LLM without retrieval (for comparison demos) | 200 |

- File-size check reads at most `max_bytes + 1` bytes — enough to know it's too big without loading a 2 GB upload into memory.
- `responses=ERROR_RESPONSES` documents the error schema for each status code in OpenAPI → visible at `/docs`.

---

## Step 6 — Tests (`tests/`)

| File | What it proves |
|---|---|
| `conftest.py` | fixtures: `HashingEmbeddings` (bag-of-words hashed into 512 buckets, stop-words removed, L2-normalised — texts sharing words get similar vectors), `FakeGenerator` (scripted answers, records calls), a ready `service`, and an HTTP `client` |
| `test_ingestion.py` | loaders (encodings, case-insensitive extension, unsupported/empty files) and chunker (size limit, overlap, metadata, invalid config) |
| `test_vectorstore.py` | ranking order, cosine range, k > size, document filter, delete, save/load round-trip, ids keep increasing after reload |
| `test_generation.py` | grounding: supported ✔, fabricated ✘, **invented year caught**, partial hallucination score = 2/3, refusal OK; prompt really contains numbered context & rules; baseline has no context; LLM errors → 503; extractive mode |
| `test_rag_and_api.py` | idempotent ingest, right-document retrieval, **irrelevant question never reaches the LLM**, **hallucinated answer not served**, persistence across restarts; every endpoint & error code incl. 3 validation cases via `parametrize` |

Why the fake embedding uses `hashlib.md5` and not Python's `hash()`: Python randomises `hash()` per process
(security feature), which would make tests non-deterministic. **MD5** = *Message Digest 5* — fine here because we
only need a stable bucket number, not security.

Run: `pytest` (from the project root with the venv active).
