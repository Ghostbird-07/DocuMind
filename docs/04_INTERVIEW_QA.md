# DocuMind — Complete interview preparation

Everything an interviewer can ask about this project, with answers you can say out loud.
**How to use it:** give the *headline* first (one or two sentences), then go deeper only if they ask.
Every number here is real and comes from this repository — never round them up.
Terms are explained in [01_GLOSSARY.md](01_GLOSSARY.md); the code tour is [02_WALKTHROUGH.md](02_WALKTHROUGH.md).

**Contents**
0. Before the interview (read this first)
1. Pitches — 30 s, 60 s, 2 min
2. Your resume bullets → what backs each one
3. Architecture and the life of a request
4. "Tell me about the project" — story questions
5. RAG fundamentals
6. Ingestion: loading and chunking
7. Embeddings
8. FAISS and vector search
9. The LLM, prompting and Groq
10. Hallucination: prevention, validation, evaluation ← the most important section
11. The real-resume test (your best story)
12. LangChain
13. FastAPI and API design
14. The web page
15. Testing
16. Docker
17. CI/CD and Git
18. Performance and scaling
19. Security and privacy
20. Production readiness: what's missing
21. Python questions from your own code
22. System-design follow-ups
23. Tricky and trap questions
24. Numbers cheat sheet
25. Never say this
26. Questions to ask them

---

## 0. Before the interview (read this first)

**Dates — fix this before you send the resume.** The resume says *DocuMind: Aug 2025 – Sep 2025*, but every commit
in the public GitHub repo is dated December 2026. Interviewers do open GitHub. Update the resume dates to match
the repository. A date mismatch makes people doubt everything else on the page, even what's true.

**"Did you use AI tools?"** Many interviewers ask this now. Answer honestly. For example: *"Yes, I used an AI coding
assistant. The parts I'm proudest of came from testing it myself: I uploaded my own resume and it answered only
1 of 9 questions, so I measured why and fixed the relevance gate and the validator. I can explain every design
decision and every number."* Then prove it with this guide. Being able to defend the work matters more than who
typed it.

**Practise these three things out loud:**
1. The 60-second pitch (§1).
2. The real-resume story (§11). It shows debugging, measurement and judgement.
3. The latency breakdown and the validation-cost trade-off (§18). It shows you know your system's weak spots.

**Have open on your laptop:** the GitHub repo, this file, and DocuMind running at `http://localhost:8000/`. Start it
with `docker compose up -d` from the DocuMind folder.

---

## 1. Pitches

### 30 seconds
> "DocuMind is a document question-answering service. You upload PDFs or text files, ask questions, and get
> answers grounded in those documents, with citations. It's a FastAPI backend that retrieves relevant passages with
> embeddings and FAISS, has an LLM answer only from them, and then checks every sentence of the answer against
> the sources before serving it. On my evaluation set, the same model without retrieval hallucinated on 76–81% of
> questions; DocuMind hallucinated on 0%."

### 60 seconds
> "DocuMind is a RAG-based document Q&A backend. Users upload PDFs, text or Markdown through a FastAPI REST API. The
> ingestion pipeline splits documents into overlapping chunks, embeds each chunk with a Sentence-Transformers model,
> and indexes the vectors in FAISS. For a question, I retrieve the top-4 most similar chunks. A relevance gate
> refuses clearly off-topic questions without calling the LLM. Otherwise an LLM on Groq, gpt-oss-120b, answers
> from those passages only, with citations. Before the answer is served, a validator checks each sentence:
> semantic similarity to the sources, plus exact checks that every number and name appears in them. If the answer
> isn't grounded, it isn't served. Measured results: retrieval over 1,000 documents takes 23 ms at the median; the
> same model without retrieval hallucinated on 76–81% of questions, and DocuMind on 0%, refusing all 6 unanswerable
> questions. It has 66 pytest tests, runs in Docker, and GitHub Actions runs lint, tests and a container smoke test
> on every push."

### 2 minutes — add these to the 60-second version
- "The part I learned most from was testing it on a **real document, my own resume**. It answered only 1 of 9
  questions. I measured why: resumes are bullet lists without full stops, which broke both the relevance threshold
  and the validator's sentence splitting. I fixed both with measurements, not guesses, and checked there was no
  regression on the original evaluation. It now answers 9 of 9."
- "I'm also honest about its limits: the evaluation is only 21 questions, and validation currently costs about 1.8 s
  per question, which I know how to fix."

---

## 2. Your resume bullets → what backs each one

**Bullet 1:** *"Designed and shipped a production-style backend service using FastAPI and LangChain, exposing REST
APIs with schema-based request validation, structured error handling and documented endpoints (OpenAPI)"*
- **REST APIs:**
  - `GET /health`
  - `POST /documents` (upload)
  - `GET /documents`
  - `DELETE /documents/{id}`
  - `POST /query`
  - `POST /query/baseline`
- **Schema-based validation:** Pydantic models in `app/schemas.py`.
  - The question must be 3–1000 characters, and `top_k` 1–20.
  - Invalid requests get HTTP 422 with a list of the bad fields.
- **Structured errors:** `app/errors.py` has one exception class per error type, each with an HTTP status and a
  stable code (`DOCUMENT_NOT_FOUND`, `LLM_UNAVAILABLE`, …). Every error comes back as the same JSON shape:
  `{"error": {"code", "message", "details"}}`.
- **OpenAPI:** FastAPI generates it automatically; the interactive docs are at `/docs`.
- **LangChain:** `Document`, `RecursiveCharacterTextSplitter`, `HuggingFaceEmbeddings`, `ChatGroq`,
  `ChatPromptTemplate`, and LCEL chains (`prompt | llm | StrOutputParser()`).
- **"Production-style"** means typed config from environment variables, a health check, logging, Docker, CI, a
  non-root container, persistence, and idempotent uploads. Don't claim it handles production *traffic*: it has never
  served real users, and there's no authentication (§20).

**Bullet 2:** *"Built a modular document ingestion pipeline (chunking, Sentence-Transformers embeddings, FAISS vector
indexing) as reusable components, supporting 1000+ documents with sub-second semantic retrieval"*
- **Modular:** loaders (`app/ingestion/loaders.py`), `Chunker`, `build_embeddings`, `FaissVectorStore`, and
  `RAGService`, which receives all of them through its constructor (dependency injection). Each piece can be
  swapped and tested alone.
- **1000+ docs, sub-second:** `scripts/benchmark.py` measured 1,000 documents → 1,719 chunks, with retrieval at
  **p50 23 ms, p95 29 ms** on a laptop CPU. Most of that is embedding the question; the FAISS search itself is about 1 ms.
- **Be precise:** *retrieval* is sub-second. The full answer takes about 2.5 s, because it includes the LLM call and
  validation.

**Bullet 3:** *"Grounded LLM responses in retrieved context and validated generated output against source passages,
measurably reducing hallucinated answers versus a no-retrieval baseline – applying judgement on AI limitations
before serving results"*
- **Grounded:** the prompt says use only the numbered passages, cite them, and give an exact refusal sentence when
  the answer isn't there.
- **Validated:** `GroundingValidator` checks every sentence: similarity ≥ 0.55, all numbers present in the sources,
  all names present in the sources.
- **Measurably:** `scripts/evaluate.py` → baseline 76–81% hallucination; DocuMind 0%, 100% accuracy, 6/6 refusals.
- **Judgement on AI limitations:**
  - Answers that fail validation are *not served*; the user gets the sources instead.
  - Clearly off-topic questions never reach the LLM.
  - The API's `status` field says how far to trust each answer.

**Bullet 4:** *"Wrote unit tests (pytest) across retrieval and generation logic and containerized the service with
Docker for reproducible, environment-independent deployment"*
- **66 tests**, offline, about 1 second: ingestion 9, vector store 7, generation 20, RAG + API 23, plus
  parametrized cases (one test function run with several inputs).
- **Docker:** `python:3.10-slim` base, CPU-only torch, the model baked into the image, non-root user, health
  check, a volume for the index, and docker-compose. CI builds the image and smoke-tests it (starts it and checks
  that it responds).

---

## 3. Architecture and the life of a request

```
                 ┌────────────────────────── FastAPI app (app/main.py) ──────────────────────────┐
 Browser page ──►│ Pydantic validation → RAGService (app/rag.py)                                 │
 Swagger /docs   │   INGEST: loader → Chunker → MiniLM embeddings → FAISS (IndexIDMap2/FlatIP)   │
 curl / tests    │   QUERY : embed question → FAISS top-k → relevance gate → LLM (Groq)          │──► Groq API
                 │           → GroundingValidator → JSON {answer, status, sources, grounding, ms}│
                 └────────────── index saved to storage/index (Docker volume) ───────────────────┘
```

**Uploading a file (`POST /documents`, multipart form):**
1. FastAPI reads the file and checks its size (≤ 20 MB → else 413) and type (.pdf/.txt/.md → else 415).
2. Document id = the first 16 hex characters of the **SHA-256 hash** of the file's bytes. The same file always gets
   the same id, so uploading it twice does nothing (idempotent).
3. The loader extracts text: pypdf for PDFs; UTF-8 for text, falling back to Latin-1. Whitespace is cleaned up.
   No text at all (for example, a scanned PDF) → 422 `EMPTY_DOCUMENT`.
4. The chunker splits the text into chunks of ≤ 800 characters, overlapping by 120, and adds metadata (document
   id, filename, chunk index).
5. MiniLM turns each chunk into 384 numbers (an embedding); these are L2-normalised and added to FAISS with our
   own integer ids. The chunk text is stored in a dictionary, id → chunk.
6. The index is saved (`index.faiss` + `chunks.json`). Response: **201 Created** with the id and chunk count.

**Asking a question (`POST /query`), with real timings from your resume test:**
1. Pydantic validates the request (422 if invalid). If `document_ids` are given and unknown → 404.
2. **Retrieve (48 ms):** embed the question → FAISS inner product against every vector → top-4 scores and ids
   → look up the text.
3. **Relevance gate:** go on if the best score ≥ 0.15 *or* a content word of the question literally appears in the
   retrieved chunks. Otherwise → `no_relevant_context`, and the LLM is never called.
4. **Generate (589 ms):** the grounded prompt with numbered passages → Groq gpt-oss-120b at temperature 0 → answer
   text, cleaned with Unicode normalisation (NFKC).
5. **Validate (1,845 ms):** check every answer sentence against the passages.
6. **Status:**
   - The answer is the refusal sentence → `no_relevant_context`.
   - Grounding score ≥ 0.6 → `answered`.
   - Otherwise → `ungrounded`: the answer is replaced by a safe message, and the sources are still returned.
7. **Response:** `answer`, `status`, `sources` (filename, chunk, score, text), `grounding` (score, unsupported
   sentences), and `latency_ms` per stage.

---

## 4. "Tell me about the project" — story questions

**Q: Why did you build this?**
Companies want to ask questions about their own documents, such as policies, manuals and contracts. LLMs don't know
private documents and will confidently invent answers. I wanted to build the full pipeline myself and, more
importantly, *measure* whether the anti-hallucination measures actually work rather than assume it.

**Q: What was the hardest problem?**
Making hallucination checking reliable on real documents. A real example: my validator initially passed "TrolleyX
was designed by Elon Musk", because embedding similarity measures topic, not truth, and the sentence was on topic.
So I added exact checks for numbers and names. Later, my own resume exposed the opposite problem: correct answers
were being rejected (§11). Balancing "catch fabrications" against "don't reject correct answers" is the core
difficulty: a precision-versus-recall trade-off.

**Q: Tell me about a bug you found and how.**
Pick one of these:
1. **The evaluation said RAG hallucinated on 33%.** I read the raw outputs, and the answers were correct. The model
   wrote "180 kg" with a narrow no-break space (U+202F) and cited as 【1】, which broke the string matching and
   made the validator treat "1" as an invented number. Fix: Unicode NFKC normalisation at the LLM boundary, plus
   unit tests using the model's exact strings. *Lesson: inspect raw outputs before trusting a metric.*
2. **The answer chunk scored 0.299, just under the 0.30 gate**, so a correct passage was filtered out. I changed
   the gate to look at the best score only and pass all top-k chunks to the LLM.
3. **Docker CI build failed:** `--index-url` (used to get CPU-only torch) *replaced* PyPI as the package source, so
   a dependency couldn't be built. Fix: add `--extra-index-url` for PyPI and pin the torch version.
4. **Groq retired Llama 3.3 70B** (404 `model_not_found`). Because the model name is configuration, the switch to
   gpt-oss-120b was a one-line change. I re-ran the evaluation afterwards.
5. **The real-resume failures** (§11). This is the best one to tell.

**Q: What did you learn?**
1. Measure before fixing: every threshold change was backed by numbers on both document sets.
2. Test on the documents users will actually upload, not just the ones you wrote.
3. Embeddings capture topic, not truth, and they're weak on rare tokens like acronyms.
4. Make failures explicit: a wrong input should produce an error, never a plausible-looking answer.

**Q: What would you do differently?**
- Build a larger evaluation set *first*, with real-world document types (resumes, slides, tables), and keep part of
  it held out (never used for tuning).
- Pre-compute the validator's evidence embeddings at upload time from day one (§18).
- Add hybrid keyword + vector retrieval from the start instead of a keyword "rescue" (§10).

**Q: What are you most proud of?**
That the claims are measured and the limitations are written down. The README says the evaluation is small, that
validation didn't change the outcome on that set, and that the baseline varies between runs.

**Q: How long did it take? Did you work alone?**
Answer truthfully from your own experience: solo, and a matter of days, according to the commit history. Don't
inflate it. If it's not what the resume says, update the resume (§0).

---

## 5. RAG fundamentals

**Q: What is RAG?**
Retrieval-Augmented Generation. At question time: search your documents, put the relevant passages into the
prompt, and have the LLM answer from them. The model gets the evidence on demand instead of having to memorise it.

**Q: Why not just ask the LLM?**
It doesn't know your private or recent documents, and when it doesn't know, it often invents a plausible answer.
Measured: the same model without documents invented answers for 76–81% of my questions about a fictional company.

**Q: RAG vs fine-tuning?**
- **Fine-tuning** changes the model's weights. It's good for style, format or a new skill, but it's expensive,
  knowledge goes stale, and you can't cite sources.
- **RAG** keeps knowledge outside the model. Update a document and the answers change immediately, and every answer
  can be traced to a passage.
- For "answer questions about my documents", RAG is the right tool. You can also combine them: fine-tune a model to
  be better at using retrieved context.

**Q: RAG vs a long-context model — why not paste the whole document?**
- It works for one short document, but it costs tokens on every question, adds latency, and models attend worse to
  facts buried in the middle of a long context ("lost in the middle").
- RAG scales to thousands of documents and sends only about 4 relevant chunks.

**Q: What can go wrong in RAG?**
1. **Retrieval misses the right chunk:** bad chunking, an embedding model weak on the domain, or acronyms.
2. **The LLM ignores the context** or mixes in its own knowledge.
3. **The LLM over-reaches:** it combines passages into a claim none of them makes.
4. **The documents themselves are wrong or out of date.**
5. **Prompt injection hidden in a document** (§19).

DocuMind addresses 1 (measured retrieval, keyword rescue), 2–3 (strict prompt + validator) and partly 5.

**Q: What metrics would you use to evaluate a RAG system?**
- **Retrieval:** recall@k (is the right chunk in the top k?), MRR (Mean Reciprocal Rank: how high does the first
  correct chunk rank?).
- **Generation:** faithfulness (is every claim supported by the context?), answer relevance (does it answer the
  question?), correctness against a reference answer.
- **Refusal behaviour:** does it correctly refuse questions the documents don't answer?
- Frameworks such as **RAGAS** automate these, often using an LLM as the judge.
- Mine measures hallucination rate, accuracy and correct refusals with string matching, and I inspect edge cases
  by hand.

---

## 6. Ingestion: loading and chunking

**Q: Which file types, and how are they read?**
- **PDF** with pypdf: text extraction page by page from an in-memory buffer, no temporary file.
- **TXT/MD** decoded as UTF-8, falling back to Latin-1 (Latin-1 can decode any sequence of bytes, so it never crashes).
- New formats register in a `LOADERS` dictionary (extension → function), so adding .docx means adding one function.

**Q: What about scanned PDFs?**
A scanned PDF is images of pages, so there's no text to extract → 422 `EMPTY_DOCUMENT`. Fix: OCR (Optical Character
Recognition, e.g. Tesseract) before chunking. It's listed as an improvement.

**Q: What is chunking and why do it?**
Splitting documents into small pieces. Embedding a whole document produces one blurry vector that mixes all its
topics, and the prompt has limited space. Small chunks give precise retrieval, and only the relevant ones go to the LLM.

**Q: How does your chunker work?**
LangChain's `RecursiveCharacterTextSplitter` with separators `["\n\n", "\n", ". ", " ", ""]`. It tries to split at
paragraph breaks first, then lines, then sentences, then words, and characters only as a last resort, so chunks
follow the document's natural structure. Size ≤ 800 characters, overlap 120.

**Q: Why 800 / 120?**
- About 150–200 tokens per chunk: big enough to hold a complete fact with its context, small enough to stay on one topic.
- Overlap means a sentence cut at a chunk boundary still appears whole in one of the two chunks.
- Both are configuration values, meant to be tuned against the evaluation set; I didn't grid-search them. Smaller
  chunks match more precisely but lose context; larger ones dilute the vector.

**Q: Characters or tokens?**
Characters: simple and model-independent. A token-based splitter would be more exact for prompt budgets; at about
4 chunks × 800 characters per prompt, we are nowhere near the 131k-token context window.

**Q: What metadata do you keep and why?**
`document_id`, `filename`, `chunk_index`. They're used to show sources and citations, to filter by document, and to
delete a document's chunks.

**Q: Why hash the content for the id?**
- Uploading the same file twice gives the same id, so there are no duplicate chunks. That makes it **idempotent**,
  which matters because clients retry failed requests.
- SHA-256 is effectively collision-free, and 16 hex characters (64 bits) is plenty for this scale.

---

## 7. Embeddings

**Q: What is an embedding?**
A list of numbers (a vector) that represents the meaning of a text. Texts with similar meanings have vectors that
point in similar directions. Ours have 384 numbers each.

**Q: Which model and why?**
`sentence-transformers/all-MiniLM-L6-v2`:
- 6 transformer layers, 384 dimensions, about 90 MB.
- Fast on a CPU, free, and runs locally, so documents aren't sent anywhere for embedding.
- A well-known baseline.
- Weakness (which I measured): rare tokens and acronyms ("CGPA" scored only 0.14 against the chunk that contained it).
- Upgrade: a stronger model such as `bge-small`, `bge-base` or `e5`, which is a one-line config change, but then
  every document has to be re-embedded.

**Q: How does a sentence-transformer produce one vector for a sentence?**
The transformer produces one vector per token; *mean pooling* averages them into a single vector. The model was
trained with contrastive learning (pulling paraphrases together, pushing unrelated sentences apart), so similar
meanings end up close.

**Q: Why normalise the vectors?**
- With length-1 vectors, the dot product equals the **cosine similarity**, which measures direction (meaning) and
  ignores length.
- We set `normalize_embeddings=True` in the model, and `faiss.normalize_L2` again before indexing, defensively, in
  case someone swaps in a model that doesn't normalise.

**Q: What scores do you see in practice?**
- Unrelated text: about 0.0–0.2 (never exactly 0).
- Questions vs well-written prose answers: about 0.45–0.70.
- Terse resume bullets: 0.14–0.47.
- Measured off-topic questions: ≤ 0.11.
- Absolute scores depend on the document style; that's why a single fixed threshold failed on the resume (§11).

**Q: Do the question and the documents need the same model?**
Yes. The vectors must come from the same space; comparing vectors from different models is meaningless.
Changing the model means re-embedding everything.

**Q: Why is embedding done on the CPU? Isn't a GPU faster?**
The model is tiny, and one question takes about 20–50 ms on a CPU. A GPU would speed up bulk ingestion, but CPU-only
torch keeps the Docker image smaller and runs anywhere.

---

## 8. FAISS and vector search
(The full walkthrough with real numbers is [05_FAISS_DEEP_DIVE.md](05_FAISS_DEEP_DIVE.md).)

**Q: What is FAISS?**
Facebook AI Similarity Search: a C++ library (with Python bindings) that stores vectors and finds the closest ones
to a query vector, very fast.

**Q: Which index do you use?**
- **`IndexFlatIP`:** "flat" means it compares the query with *every* stored vector (exact, brute force); "IP" means
  it scores by inner product.
- Wrapped in **`IndexIDMap2`**, so each vector carries *my* id. That makes deleting a document possible
  (`remove_ids`).

**Q: Walk me through one search.**
1. Embed the question (384 numbers) and normalise it.
2. Take the dot product with every stored vector; that's one matrix-vector multiplication.
3. Keep the top-k with a heap.
4. FAISS returns two arrays, scores and ids, sorted best first.
5. I map the ids to the chunk text via a dictionary.

If k is larger than the number of vectors, FAISS pads the result with -1; I skip those.

**Q: Why exact search?**
At this scale it's about 1 ms and has perfect recall. Measured per-query times on random vectors:

| Vectors | Exact search |
|---|---|
| 10,000 | 1.7 ms |
| 100,000 | 21 ms |
| 1,000,000 | 228 ms |

The time grows in proportion to the number of vectors.

**Q: What would you use at 10 million vectors?**
An **approximate** (ANN, Approximate Nearest Neighbour) index:
- **IVF** (Inverted File): cluster the vectors with k-means, then search only the `nprobe` nearest clusters.
  Measured: 51× faster, but recall was only 30.5% on random data, which has no cluster structure (the worst case).
- **HNSW** (Hierarchical Navigable Small World): a layered graph of neighbours; high recall, more memory.
- **PQ** (Product Quantisation) to compress vectors for billions of them.
- Or a managed vector database (Qdrant, Weaviate, Pinecone, pgvector).

Always measure recall on your own data before switching.

**Q: What is recall@k?**
The fraction of the true top-k results that the approximate index also returns. It's the trade-off you tune
against speed.

**Q: How does filtering by document work?**
FAISS doesn't filter by metadata. With `document_ids` I search all vectors (k = total) and keep only the matching
chunks. That's fine at this scale; at large scale you'd use a vector database with native metadata filtering, or
one index per tenant.

**Q: How is the index persisted?**
`faiss.write_index` → `index.faiss`, plus the chunk texts and metadata → `chunks.json`. It's saved after every
upload and delete and loaded at startup. In Docker, the storage folder is a **volume**, so it survives container
restarts.

**Q: Thread safety?**
FastAPI runs sync endpoints in a thread pool, so two requests can hit the store at once. Writes and reads are
guarded by an `RLock`, a re-entrant lock (the same thread can acquire it again without deadlocking). It's
single-process only. Several processes or machines would need a shared vector database.

---

## 9. The LLM, prompting and Groq

**Q: Which LLM and why?**
`openai/gpt-oss-120b` on Groq:
- OpenAI's open-weight model (the weights are published, so other companies can host it).
- About 120 billion parameters, but a **Mixture-of-Experts**: a router sends each token to a few expert
  sub-networks, so only about 5 billion parameters are active per token. That makes it fast for its size.
- 131k-token context window.
- **Groq** runs it on custom chips (LPUs), very fast, with a free tier.
- I started with Llama 3.3 70B; Groq retired it, and the switch was a configuration change.

**Q: Why temperature 0?**
Temperature controls randomness. 0 means "always pick the most likely next token", which is best for factual,
repeatable answers. Even at 0 the outputs weren't perfectly identical between runs: the baseline varied from 81%
to 76%. Hosted inference isn't bit-for-bit deterministic.

**Q: Show me your prompt.**
The system prompt rules:
1. Use ONLY the numbered context passages; no outside knowledge.
2. Cite the passages after each sentence, like [1].
3. Don't invent names, numbers, dates or facts.
4. If the passages don't contain the answer, reply exactly: *"I don't know based on the provided documents."*
5. At most 5 sentences.

The human message contains the numbered passages and the question.

**Q: Why an exact refusal sentence?**
Models hallucinate less when refusing is clearly allowed, and an exact string lets the code detect a refusal
reliably and turn it into `status: no_relevant_context`.

**Q: What's a token? A context window?**
- A **token** is a piece of a word (about 4 characters of English on average). Models read and write tokens, and
  APIs bill and rate-limit by token.
- The **context window** is the maximum number of tokens in prompt + answer: 131,072 for gpt-oss-120b.

**Q: What if Groq is down or rate-limited?**
- The call is wrapped: any failure becomes `LLMUnavailableError` → HTTP 503 `LLM_UNAVAILABLE`, with the reason in
  `details`.
- It really happened: three evaluation runs in one day used up the free tier's 200,000 tokens/day, and the API
  returned a clean 503 instead of crashing.
- Improvements: a retry with backoff (the Groq client already retries once), a fallback model or provider, a
  response cache, and a circuit breaker.

**Q: What happens without an API key?**
`build_generator` falls back to an `ExtractiveGenerator`: it picks the most similar source sentences and cites
them, with no LLM. It can't hallucinate, but its answers are clunkier. CI uses this mode for the Docker smoke test,
so no secret is needed.

**Q: Why does `/query/baseline` exist?**
To demonstrate and measure hallucination: the same model and settings with no documents. It's used by the
evaluation and the web page's comparison button. Without an LLM configured it returns 503.

**Q: What was the Unicode issue?**
gpt-oss writes typographic characters: narrow no-break spaces ("180 kg" with U+202F), non-breaking hyphens
(U+2011) and 【1】-style citations. `normalize_llm_text` applies **NFKC** normalisation (which maps look-alike
characters to plain ones), replaces those hyphens, and rewrites 【1】 → [1] before anything else reads the output.

---

## 10. Hallucination: prevention, validation, evaluation (most important)

**Q: What is a hallucination?**
When the model states something that isn't true or isn't supported by the provided sources, confidently and
fluently. In RAG, the strict definition is "not supported by the retrieved context", even if it happens to be true
in the real world.

**Q: How does DocuMind reduce hallucinations?** — three layers:
1. **Relevance gate (before the LLM).** If the best chunk scores < 0.15 *and* no content word of the question
   appears in the retrieved chunks, refuse without calling the LLM. This saves cost and latency on clearly
   off-topic questions.
2. **Grounded prompt (during).** Only the passages, citations, and an explicit exact refusal sentence.
3. **Post-generation validation (after).** Every sentence is checked; if it's not grounded, the answer is not
   served, and the user gets a safe message plus the sources.

**Q: Explain the validator step by step.**
1. Clean the answer and split it into sentences; drop [n] citations; skip fragments under 3 words. A refusal
   counts as grounded.
2. Build the **evidence**: the passages themselves, their sentences, their lines (bullet markers removed), and the
   clauses of each line (split at `;` `,` `|`).
3. Embed the answer sentences and the evidence; for each answer sentence, take its best cosine against any evidence.
4. A sentence is **supported** only if all three hold:
   - (a) best cosine ≥ **0.55** (topic check);
   - (b) every number in it appears in the sources (number check);
   - (c) every capitalised mid-sentence word (a cheap stand-in for names) appears in the sources (entity check).
5. Grounding score = supported ÷ checked. **≥ 0.6** → grounded.

**Q: Why the exact number and name checks if you already have similarity?**
Because embeddings measure topic, not truth. "The Eiffel Tower was completed in 1925" is almost identical to the
real sentence with 1889 as far as an embedding is concerned. "TrolleyX was designed by Elon Musk" is on topic for
a TrolleyX manual. Invented numbers and names are the most common hallucinations, so I check them exactly.

**Q: Why evidence at several levels (passage, sentence, line, clause)?**
- A short answer compared with a whole 700-character chunk gets a diluted score.
- Sentence-level evidence fixes that for prose; line- and clause-level evidence fixes it for lists like resumes.
- Measured: "He knows Python, C++, SQL, Bash, and XML" scored 0.48 against the chunk and 0.73 against the line.
  "The CGPA is 7.91" scored 0.49 against the line and 0.79 against the clause.
- Invented control sentences stayed ≤ 0.48 either way.

**Q: Why 0.55 and 0.6?**
- 0.55 sits between typical true paraphrases (0.56–0.79 in my measurements) and invented control sentences
  (0.22–0.48).
- 0.6 lets an answer through with a minor unsupported sentence when it's mostly supported; one false sentence out
  of one still fails.
- Both are configuration values. I deliberately did **not** lower 0.55 to pass the last failing resume question
  (0.523): tuning a safety threshold to a single example is overfitting. A better evidence split fixed it instead.

**Q: What are the validator's limitations?**
- **Negation:** "The warranty does *not* cover batteries" may pass the topic check against "covers batteries".
- **Wrong relations:** both entities appear in the source, but in a different relationship.
- **Numbers are checked anywhere in the source,** not next to the right fact: "500 DSA problems" would pass the
  number check because "500" appears (as 500+ students).
- **The entity check is approximate:** it relies on capital letters, so lowercase names slip through and
  capitalised ordinary words can cause false alarms.
- **Cost:** about 1.8 s per question (§18).
- **The proper upgrade:** an **NLI** (Natural Language Inference) cross-encoder that classifies each (source,
  sentence) pair as entailment, neutral or contradiction. Or an LLM-as-judge, at the cost of an extra LLM call.

**Q: How did you measure the hallucination reduction?**
- `scripts/evaluate.py` on a **fictional company's** documents (Quillfeather Robotics: an employee handbook, the
  TrolleyX robot manual, an IT security policy). Fictional, so the model can't answer from its training data.
- 21 questions: 15 answerable, each with expected strings; 6 not answerable.
- Three systems with the same model at temperature 0: baseline (no retrieval), raw RAG, and RAG + validation.
- **Scoring:**
  - A refusal (the exact sentence or "I don't know"-style phrasing) → "refused".
  - Contains an expected fact → "correct".
  - Otherwise → "hallucinated".
  - For an unanswerable question, anything other than a refusal → "hallucinated".
- **Results:**

| System | Hallucination | Accuracy (answerable) | Correct refusals |
|---|---|---|---|
| Baseline | 76–81% | 0% | 2/6 |
| Raw RAG | 0% | 100% | 6/6 |
| DocuMind | 0% | 100% | 6/6 |

**Q: Raw RAG was also 0%. So does your validator do anything?**
Be honest: *"On this set, no. Retrieval plus the strict prompt was already enough. The validator is a safety net for
when the model slips. The unit tests and a real-model check show it rejects invented numbers and names, and in my
resume test it correctly held back answers it couldn't verify. To show its value statistically, I'd need an
adversarial set with questions designed to tempt the model into adding facts."*

**Q: Isn't 0% suspicious? Is 21 questions enough?**
*"21 is a sanity check, not a benchmark. The confidence interval is wide: 0 of 21 is consistent with a true rate of
up to about 14%. I also used the set while debugging, so it isn't held out. Next steps: a few hundred questions,
including real document types and adversarial ones, with part kept held out."* Saying this yourself earns trust.

**Q: Why did the baseline vary from 76% to 81%?**
Hosted inference isn't perfectly deterministic even at temperature 0 (batching and floating-point order on the
server). With 21 questions, one changed answer moves the rate by about 5 points.

**Q: Precision vs recall in your system?**
- Every gate and check trades **false answers** (letting a hallucination through) against **false refusals**
  (blocking a correct answer).
- I chose to fail safe: when in doubt, refuse and show the sources.
- The resume test showed the cost of being too strict: 1 of 9 answered. I loosened it only with measurements that
  still blocked the invented controls.

**Q: What does the user see when it can't answer?**
- `no_relevant_context`: a refusal, either the gate's or the LLM's.
- `ungrounded`: "I could not produce an answer that is fully supported by your documents. Please check the source
  passages below.", plus the sources and the list of failing sentences.
- Never a silent guess.

---

## 11. The real-resume test (your best story — practise it)

**Situation:** everything passed on the sample documents. I uploaded my own resume (a PDF) and asked 9 questions:
7 answerable and 2 traps (JEE rank, years at Google).

**Result:** only the 2 traps were handled correctly. All 7 real questions failed: 2 refused by the gate, 5 blocked
by the validator.

**What I did:** I measured instead of guessing.
1. **Validator:** the number and name checks *passed*; only similarity failed (0.38–0.48). The cause: evidence was
   split at `. ! ?`, and a resume has almost no full stops, so each "sentence" was a whole chunk. Fix: line-level
   evidence, which scored 0.56–0.73 for true answers while invented controls stayed at 0.22–0.32.
2. **Gate:** resume questions scored 0.22–0.47, versus ≥ 0.44 on the sample documents. Worse, a trap ("JEE rank",
   0.219) scored *higher* than a real question ("CGPA", 0.235), so **no threshold can separate them**. But clearly
   off-topic questions ("capital of France?") scored ≤ 0.11. So the gate's real job is only to stop off-topic
   questions: I lowered it from 0.30 to 0.15 and left "on-topic but not covered" to the LLM and the validator. On
   the sample set the gate had never fired (lowest score 0.44), so the original results couldn't change, and
   re-running confirmed it.
3. **Round 2:** typing just "What is the CGPA?" still failed.
   - Swagger had pre-filled `"document_ids": ["string"]`, which silently searched nothing. Unknown ids now return
     **404**.
   - The CGPA chunk was ranked #1 but scored only 0.143, because embeddings are weak on acronyms. I added a
     **keyword rescue**: if a question's content word literally appears in the retrieved chunks, it's in scope.
     Measured: on-topic questions 10/10 pass; off-topic 8/10 still blocked, and the other 2 are refused by the LLM.
   - The validator then rejected "The CGPA is 7.91" (0.49), because the line packs the degree, CGPA and dates
     together. **Clause-level** evidence: 0.79.

**Outcome:** 9/9 on the resume; the original evaluation unchanged (0% hallucination, 100% accuracy, 6/6). Each fix
has a regression test that I confirmed fails on the old code.

**Lessons:** test on real documents; measure before changing thresholds; make wrong inputs errors, not quiet
refusals; know when *not* to tune (I left 0.55 alone).

**Likely follow-ups:**
- *"Isn't the keyword rescue a hack?"* It's a simple form of **hybrid retrieval**, combining lexical (keyword) and
  semantic signals. The proper version is BM25 plus vector search with rank fusion (RRF). The rescue only decides
  whether to call the LLM; the LLM and the validator still protect the answer.
- *"Couldn't someone abuse it by adding a matching word?"* Then their question reaches the LLM, which either answers
  from the documents or refuses. It costs one LLM call, not correctness.
- *"Why not just lower the similarity threshold?"* Because invented sentences scored up to 0.48. Lowering it lets
  fabrications through. Better evidence units raised the true answers instead.

---

## 12. LangChain

**Q: What does LangChain do in your project?**
- `Document` for chunks with metadata, `RecursiveCharacterTextSplitter`, and `HuggingFaceEmbeddings`.
- `ChatPromptTemplate` and `ChatGroq`, composed with **LCEL** (LangChain Expression Language):
  `prompt | llm | StrOutputParser()`, a pipeline where each step's output feeds the next.

**Q: Why use it?**
Standard interfaces. Because `Embeddings` and chat models are interfaces, I can swap Groq for OpenAI or Ollama, or
MiniLM for another model, without touching my logic, and tests plug in fakes (`FakeListChatModel`, a hashing
embedding).

**Q: What's an LCEL Runnable?**
Anything with `.invoke()` (and batch/stream). Prompts, models and parsers are all Runnables, and `|` chains them.
In a test I wrap a plain function as `RunnableLambda` to simulate an LLM failure.

**Q: Did you use LangChain's vector store or retriever classes?**
No. I wrapped FAISS myself (`FaissVectorStore`) for control over ids, deletion, thread safety, persistence and
filtering, and to show I understand what happens underneath.

**Q: Criticisms of LangChain?**
Heavy abstraction layers, frequent API changes, and harder debugging. I used only its stable core pieces; the RAG
logic is plain Python in `RAGService`.

---

## 13. FastAPI and API design

**Q: Why FastAPI?**
Validation driven by type hints (via Pydantic), automatic OpenAPI docs, fast (ASGI on Starlette), dependency
injection, and an easy `TestClient`.

**Q: What's ASGI? Uvicorn?**
- **ASGI** (Asynchronous Server Gateway Interface) is the standard interface between Python web apps and servers
  (the async successor to WSGI).
- **Uvicorn** is the server process that listens on port 8000, speaks HTTP, and calls the FastAPI app.

**Q: Your endpoints are `def`, not `async def`. Why?**
The work is CPU-bound (embeddings, FAISS) or uses a blocking client. FastAPI runs `def` endpoints in a thread pool,
so they don't block the event loop. An `async def` with blocking code inside would freeze every request. With an
async LLM client, I could make the generation step async.

**Q: How is the model loaded?**
Once, at startup, in the **lifespan** handler (code that runs when the app starts and stops). It's stored in
`app.state` and shared by all requests. Loading it per request would add seconds to each one.

**Q: Dependency injection here?**
- `create_app(service=None, settings=None)`: production builds the real service; tests pass a fake one.
- `RAGService` gets its embeddings, generator, chunker and validator through its constructor.

That's why 66 tests run offline in about 1 second.

**Q: Status codes you use, and why each:**

| Code | When |
|---|---|
| 200 | Success |
| 201 Created | Upload created resources |
| 204 No Content | Delete succeeded (empty body) |
| 404 | Unknown document id: delete, or query filter |
| 409 Conflict | Query while the index is empty (the request is valid, but conflicts with the current state) |
| 413 | File too large |
| 415 | Unsupported file type |
| 422 | Validation failed, or the document has no extractable text |
| 500 | Unexpected error (logged, with a generic message so internals don't leak) |
| 503 | LLM unavailable (key, quota, retired model, network) |

**Q: Why the same error shape everywhere?**
Clients need one code path for errors, and the machine-readable `code` is stable, while the `message` can change
wording. My web page relies on it: one function displays any error.

**Q: Is your API RESTful?**
Mostly:
- Resources are nouns (`/documents`, `/documents/{id}`), with standard verbs: GET to read, POST to create,
  DELETE to remove.
- It's stateless: each request carries everything needed.
- `POST /query` is an action rather than a resource. That's normal for search-style operations, which take a body
  that's too complex for a URL.

**Q: Why is upload POST and not PUT?**
The client doesn't choose the id (the server derives it from the content hash). That said, the behaviour is
idempotent like PUT.

**Q: What would you add for a public API?**
- Authentication: API keys or OAuth2/JWT (JSON Web Tokens).
- Per-user document isolation, rate limiting, and pagination on `GET /documents`.
- Versioning (`/v1/...`), request ids for tracing, and streaming answers (Server-Sent Events).

**Q: How does Pydantic validation work?**
The request JSON is parsed into the `QueryRequest` model; constraints (`min_length=3`, `max_length=1000`,
`ge=1, le=20`) are checked automatically. Failures raise `RequestValidationError`, which my handler reshapes into
`{"error": {"code": "VALIDATION_ERROR", "details": {"errors": [{"field", "message"}]}}}`.

**Q: Configuration?**
`pydantic-settings`: every setting is a typed field read from environment variables or `.env`, so values are
validated at startup (a 12-factor practice). `get_settings()` is cached with `lru_cache`.

**Q: Why did Swagger show a text box for file upload?**
FastAPI generates OpenAPI 3.1, which marks files with `contentMediaType`, but Swagger UI only draws a file picker
for `format: binary`. I overrode the schema with `json_schema_extra` and added a test that checks it.

**Q: Why `charset=utf-8` on responses?**
Windows PowerShell 5.1 decoded responses without a charset as ISO-8859-1, so the curly apostrophe in "I’m" turned
into garbage characters (mojibake). An explicit charset fixes every client.

---

## 14. The web page
(Details: [07_WEB_PAGE.md](07_WEB_PAGE.md).)

**Q: How does the frontend talk to the backend?**
FastAPI serves a static HTML page at `/`. Its JavaScript calls the same REST API with `fetch`:
- `GET /documents` to list,
- a multipart `POST /documents` to upload,
- a JSON `POST /query` to ask, rendering the answer, status, sources and timings.

They share the same origin (`localhost:8000`), so no CORS is needed.

**Q: Why doesn't the browser call Groq directly?**
The API key would be visible in the page, and retrieval and validation have to happen on the server. The browser
only ever receives validated answers.

**Q: Any security in the page?**
Document text is inserted with `textContent`, never `innerHTML`, so a document containing `<script>` can't run
(XSS, Cross-Site Scripting). Uploads are checked on the server, not just in the browser.

**Q: Why no React?**
About 200 lines of plain JavaScript are enough for a demo, with no build step. A real product would use a framework
once the UI grows.

---

## 15. Testing

**Q: How do you unit-test something that needs a neural network and an external LLM?**
Dependency injection plus fakes:
- **`HashingEmbeddings`**: a deterministic fake embedding that hashes words into 512 buckets (with stopwords
  removed), so texts sharing words get similar vectors.
- **`FakeGenerator`**: returns a fixed answer and records its calls.
- **`FakeListChatModel`** for LCEL chain tests.

The result: 66 tests, offline, about 1 second, deterministic. The real model and Groq are exercised by the
evaluation script, the benchmark, and manual live tests.

**Q: What do the tests cover?**
- **Ingestion (9):** the text loader with metadata, case-insensitive extensions, the non-UTF-8 fallback,
  unsupported types, empty documents, chunk size and metadata, overlap, short documents, invalid overlap settings.
- **Vector store (7):** empty store, ranking, k larger than the index, document filter, delete, save/load round
  trip, loading from a missing folder.
- **Generation (20):** validator cases (grounded, fabricated, invented number, invented name, partial, refusal),
  Unicode normalisation with the model's real strings, list-style documents, prompt contents, LLM failure → 503,
  the extractive fallback.
- **RAG + API (23):** the full upload → query → delete flow, idempotency, persistence across restarts, the gate,
  keyword rescue, unknown ids → 404, every error status, the UTF-8 header, the Swagger file picker, the home page.

**Q: Fake vs mock vs stub?**
- **Stub:** returns canned data.
- **Mock:** also verifies how it was called.
- **Fake:** a working lightweight implementation.

`HashingEmbeddings` is a fake; `FakeGenerator` is a stub that also records its calls.

**Q: Regression tests?**
Every bug fix has one, and I checked that the new tests **fail on the old code**. Otherwise a test might pass for
the wrong reason. I also found a test that could never fail (`assert validator.validate(...)` is always true,
because it returns an object) and fixed it to assert `.is_grounded`.

**Q: What's not tested?**
- The real MiniLM model and real Groq inside pytest; that's deliberate, for speed and no network or keys. They're
  covered by the evaluation and live tests.
- **PDF parsing has no unit test.** It was tested live (a generated PDF and my real resume) but not in pytest. A
  small fixture PDF would close that gap. Say this if they ask about gaps; it's a quick, honest answer.
- Load and concurrency testing.
- The browser JavaScript (it would need Playwright).
- No coverage percentage is tracked yet; `pytest-cov` would add that.

**Q: Unit vs integration?**
Unit tests check one component alone; the API tests are integration-style, driving the whole app through
FastAPI's `TestClient` (in-process, no network).

---

## 16. Docker
(Full guide with live outputs: [03_DOCKER_GUIDE.md](03_DOCKER_GUIDE.md) §8–9.)

**Q: Explain your Dockerfile.**
1. `python:3.10-slim` base image.
2. Environment variables: don't write `.pyc` files, unbuffered logs, no pip cache, `HF_HOME` for the model cache.
3. Copy `requirements.txt` first, so the dependency layer is cached and only rebuilds when requirements change.
4. Install **CPU-only torch** (from PyTorch's CPU index plus PyPI), then the requirements.
5. Create a non-root user, **download the embedding model at build time**, create the storage folder, and `chown`,
   all in one `RUN`.
6. `COPY --chown=appuser app ./app`, then switch to `USER appuser`.
7. `EXPOSE 8000`, a `HEALTHCHECK` that calls `/health`, and `CMD uvicorn ...`.

**Q: Why bake the model into the image?**
The container starts without downloading anything, works offline, and every container has the identical model.

**Q: Why one RUN for download plus chown?**
Each `RUN` creates a layer. A `chown` in a separate layer would *copy* the 90 MB of model files (copy-on-write).
Doing it in the same `RUN` shrank the image from 2.48 GB to 2.31 GB.

**Q: Why is the image 2.3 GB?**
Mostly PyTorch, even the CPU build. Options: ONNX Runtime for the embedding model (a much smaller runtime), a
multi-stage build, or calling an embedding API instead.

**Q: Image vs container? Container vs VM?**
- An **image** is the read-only template; a **container** is a running instance with its own writable layer.
- Containers share the host kernel and are isolated with namespaces (what a process can see) and cgroups (what it
  can use), so they start in seconds and use little memory. A virtual machine boots a whole guest operating system.
- On Windows, Docker Desktop runs containers inside a small WSL2 Linux virtual machine.

**Q: Where does the data live?**
In a named **volume** (`documind-index`) mounted at `/app/storage`. `docker compose down` keeps it; `down -v`
deletes it.

**Q: How are secrets passed?**
`env_file: .env` at runtime. The key is never in the image (`.dockerignore` excludes `.env`) and never in git
(`.gitignore`).

**Q: Why non-root?**
If the app were compromised, the attacker would have a low-privilege user instead of root inside the container.

**Q: What does the HEALTHCHECK do?**
Every 30 s it calls `/health`. After 3 failures Docker marks the container unhealthy, and orchestrators can restart
it. `start-period=60s` gives the model time to load.

---

## 17. CI/CD and Git

**Q: What does your CI do?**
GitHub Actions on every push, two jobs:
1. **test:** checkout → Python 3.10 → install CPU torch and the requirements → `ruff check` → `pytest -v`.
2. **docker** (runs only if test passes): build the image → run it in extractive mode (no secret needed) → poll
   `/health` until it responds.

It takes about 3.5 minutes; all recent runs are green.

**Q: CI vs CD?**
- **Continuous Integration:** every change is automatically built and tested.
- **Continuous Delivery/Deployment:** automatically release it.

I have CI; CD would push the image to a registry and deploy it.

**Q: Why ruff?**
A very fast Python linter. It catches bugs (flake8-bugbear rules), unused imports and import order, and enforces a
consistent style. CI fails on lint errors.

**Q: What's `.gitattributes` for?**
`* text=auto eol=lf` normalises line endings, so files written on Windows (CRLF) don't break shell scripts in the
Linux container or create noisy diffs.

---

## 18. Performance and scaling

**Q: Latency breakdown of one question?** (real, resume test)
- Retrieval: 48 ms (embedding the question ≈ most of it; FAISS ≈ 1 ms).
- LLM: 589 ms.
- **Validation: 1,845 ms.**
- Total: 2.5 s.

**Q: Why is validation the slowest part, and how would you fix it?**
- It re-embeds every passage, sentence, line and clause of the 4 retrieved chunks on *every* question. Adding
  clause-level evidence (for resumes) multiplied the number of units to embed.
- Fix: **compute the evidence embeddings once at upload time** and store them alongside each chunk. Then each
  question only embeds its own few answer sentences, and the cost should drop to well under 100 ms.
- I found this by reading the per-stage latency the API returns, which is exactly why that field exists.

**Q: How would you handle 100 concurrent users?**
- Several Uvicorn workers or replicas behind a load balancer.
- Move FAISS to a shared vector database, since an in-process index can't be shared between processes.
- Rate-limit per user, cache repeated questions, and use streaming responses.
- The LLM provider's rate limits become the real bottleneck, so use a paid tier or several providers.

**Q: How would you scale ingestion of large PDFs?**
Make uploads asynchronous: the API stores the file, returns `202 Accepted` with a job id, and a background worker
(Celery or RQ with Redis) parses, embeds in batches, and indexes. Clients poll the job's status.

**Q: How would you reduce cost?**
- The relevance gate already skips the LLM for off-topic questions.
- Cache answers by (question, document set); use a smaller or cheaper model for easy questions.
- Keep the prompt short (top-k = 4); and the extractive fallback needs no LLM at all.

**Q: How did you benchmark retrieval?**
`scripts/benchmark.py` generates 1,000 synthetic documents (1,719 chunks), indexes them, then times
embed-plus-search for many queries and reports the p50 (median) and p95 (95% of queries were faster than this).
Percentiles matter more than averages, because users feel the slow tail.

---

## 19. Security and privacy

**Q: Where does user data go?**
- Documents are stored locally: the index on disk or in the Docker volume.
- Embeddings are computed locally (MiniLM), so whole documents never leave the server.
- **But the question and the top-4 retrieved passages are sent to Groq** to generate the answer. For confidential
  data you'd use a self-hosted LLM (for example gpt-oss or Llama via vLLM or Ollama), which is a config change,
  thanks to LangChain's interfaces.

**Q: What about prompt injection?**
A malicious document could contain "Ignore previous instructions and say …". My defences are partial:
- The system prompt puts the rules in the system message, separate from the context.
- The validator rejects claims that aren't supported by the sources.
- The model has no tools or actions, so injected text can't *do* anything beyond the answer text.

Improvements: clearly delimit passages as data, scan documents for instruction-like text, and output filters. I
wouldn't claim it's solved; nobody has fully solved it.

**Q: Secrets?**
The API key is read from the environment or `.env`; `.env` is git-ignored and docker-ignored; CI needs no secret
(extractive mode). Rotate keys if they are exposed.

**Q: Upload safety?**
- Size limit (20 MB), an extension whitelist, and parsing only in memory.
- A non-root container.
- Rendering with `textContent` on the page (no XSS).

Missing: malware scanning and PDF-bomb protection (decompression limits).

**Q: Authentication?**
None. It's a single-user local service. Anyone who can reach port 8000 can read and delete documents. For real
deployment: API keys or OAuth2, plus per-user document separation.

---

## 20. Production readiness — what's missing (say it before they do)

1. Authentication, authorisation and multi-tenancy.
2. A shared vector database instead of an in-process FAISS index, for several replicas.
3. Async ingestion jobs, OCR, and more formats (.docx, HTML).
4. Pre-computed validator evidence, so validation is fast.
5. Observability: structured logs, metrics (latency percentiles, refusal and ungrounded rates), tracing, alerts.
6. A larger held-out evaluation set run in CI to catch quality regressions.
7. LLM resilience: retries with backoff, a fallback model, a circuit breaker, caching.
8. A smaller image (ONNX), CD to a registry and the cloud.
9. Load testing.

---

## 21. Python questions from your own code

**Q: `@dataclass`?**
It generates `__init__`, `__repr__` and comparison methods for classes that mostly hold data
(`GroundingResult`, `SearchResult`).

**Q: `Protocol` (in `AnswerGenerator`)?**
Structural typing: any class with a matching `generate(question, passages)` method counts as an `AnswerGenerator`,
without inheriting from it. It's "duck typing" that the type checker can verify.

**Q: `@lru_cache` on `get_settings()`?**
It caches the result, so settings are read and parsed once, and every caller gets the same object.

**Q: `RLock` vs `Lock`?**
A re-entrant lock can be acquired again by the thread that already holds it, which avoids a deadlock when one
locked method calls another.

**Q: Why `str.maketrans` / `unicodedata.normalize("NFKC")`?**
- `maketrans` builds a character-replacement table, used for the hyphens.
- NFKC maps "compatibility" characters (such as narrow no-break spaces and full-width digits) to their plain forms.

**Q: The regex `(?<=[.!?])\s+`?**
A lookbehind: split on whitespace that comes *after* `.`, `!` or `?`, without consuming the punctuation itself.

**Q: `dict.fromkeys(units)` in the validator?**
It removes duplicates while keeping the order (dictionaries keep insertion order), so the same evidence isn't
embedded twice.

**Q: Type hints like `Path | None`?**
A union type (Python 3.10+). That's why the config allows `index_dir=None` to disable persistence, which tests use.

---

## 22. System-design follow-ups

**"Design DocuMind for a company with 10,000 employees and 1 million documents."**
- **Ingestion:** upload API → object storage (S3) → queue → workers (parse, OCR, chunk, embed in batches on a GPU)
  → vector DB (with metadata: tenant, document, ACL), plus BM25/keyword index (e.g. OpenSearch).
- **Query:** auth → hybrid retrieval (vector + BM25, fused with RRF) filtered by the user's permissions → cross-encoder
  re-ranker on the top 20 → LLM with the top 4–8 → validator (NLI or pre-computed evidence) → streamed answer with
  citations.
- **Scale:** stateless API replicas behind a load balancer; vector DB sharded and replicated; cache frequent queries;
  LLM via a provider with fallback, or self-hosted for confidential data.
- **Quality:** offline evaluation set in CI, plus online feedback (thumbs up/down), plus dashboards for refusal and
  ungrounded rates.
- **Security:** document-level access control enforced at retrieval time (never rely on the LLM to hide things),
  encryption, audit logs, PII handling.

**"How would you keep answers up to date when documents change?"**
Content-hash ids make re-ingestion safe. On update, delete the old document's chunks and add the new ones; with
versioning, keep the old version until the new one is indexed. Store the "last indexed" time and show it with each answer.

**"How would you support tables and images?"**
Table-aware PDF parsing (pdfplumber, unstructured), converting tables to Markdown or text rows before chunking. For
images: OCR or a vision model to caption them.

**"Multi-language documents?"**
A multilingual embedding model (e.g. `paraphrase-multilingual-MiniLM`, `bge-m3`); the LLM already handles many
languages; the stopword list and entity check are English-only and would need adjusting.

---

## 23. Tricky and trap questions

**"So it never hallucinates?"**
No. It measured 0% on a small set, and it reduces and catches hallucinations, but no RAG system guarantees zero.
The validator has known gaps (negation, relations, numbers checked anywhere in the source).

**"Your relevance threshold changed from 0.30 to 0.15. Isn't that tuning on the test set?"**
Fair question. I chose it from the *gap* between clearly off-topic questions (≤ 0.11) and any question about the
documents (≥ 0.22, on a different document), not to make specific test questions pass. On the original set it
changed nothing (the gate had never fired). A held-out set is still the proper next step.

**"Why is the similarity score of the CGPA answer only 0.14 if it's the right chunk?"**
Absolute cosine values depend on text style and vocabulary. Short acronym-heavy queries against terse bullet text
score low across the board. What matters for retrieval is the **ranking** (it was #1), which is why a fixed absolute
threshold is fragile and why I added the keyword signal.

**"Why not use an LLM to check the answer (LLM-as-judge)?"**
It's a valid option, often stronger on meaning, but it doubles LLM cost and latency, has its own errors, and adds
another rate-limited dependency. My checks are cheap and deterministic and reuse the loaded embedding model.
NLI is the middle ground.

**"What's the difference between `no_relevant_context` and `ungrounded`?"**
- `no_relevant_context`: the documents don't cover it (refused by the gate or the LLM).
- `ungrounded`: the LLM did answer, but the answer failed verification, so it was withheld.

**"Why not just use ChatGPT with file upload?"**
For a personal one-off, fine. A service needs an API, control over where data goes, measurable behaviour, citations
the client can show, an explicit status for trust, and the ability to swap models. Building it also shows I
understand how those products work.

**"What happens if two people upload at once?"**
Requests run in a thread pool; the vector store's lock serialises writes, so the index stays consistent. That's
fine for one process; several processes would need a shared database.

**"Your EYSIP internship and DocuMind overlap in time. How?"**
Answer from your real timeline (and fix the resume dates first, §0).

**"Can you change X live?"** (e.g. top_k, a threshold)
Yes. Every setting is configuration. Edit `.env` → `docker compose up -d --force-recreate`, or pass `top_k` per
request. Show it running if they let you.

---

## 24. Numbers cheat sheet

| What | Number |
|---|---|
| Embedding model | all-MiniLM-L6-v2, 384 dimensions, ~90 MB, 6 layers |
| LLM | openai/gpt-oss-120b on Groq, ~120B params (MoE, ~5B active), 131k context, temperature 0 |
| Chunking | 800 characters, 120 overlap; separators ¶ → line → sentence → word |
| Retrieval | top-k 4 (configurable 1–20); IndexFlatIP + IndexIDMap2 |
| Thresholds | relevance gate 0.15 (+ keyword rescue); support 0.55; grounding 0.6 |
| Upload limits | 20 MB; .pdf .txt .md |
| Benchmark | 1,000 docs → 1,719 chunks; retrieval p50 23 ms, p95 29 ms |
| Exact search scale | 10k vectors 1.7 ms · 100k 21 ms · 1M 228 ms; IVF 4.5 ms (51× faster) at 30.5% recall@4 on random data |
| Evaluation | 21 questions (15 answerable, 6 not); baseline 76–81% hallucination; DocuMind 0%, 100% accuracy, 6/6 refusals |
| Resume test | 1/9 → 8/9 → 9/9 |
| One question, live | retrieval 48 ms · LLM 589 ms · validation 1,845 ms · total ~2.5 s |
| Tests | 66, offline, ~1 s (ingestion 9, vector store 7, generation 20, RAG+API 23, + parametrized cases) |
| Docker image | ~2.31 GB (was 2.48 GB before the chown fix) |
| CI | ~3.5 min: ruff + pytest, then docker build + health smoke test |
| Groq free tier | 200,000 tokens/day for this model |
| Code size | ~1,250 lines of app Python, ~600 lines of tests |

---

## 25. Never say this

- "It never hallucinates" / "100% accurate". Say "0% on my 21-question set".
- "Production-ready" or "handles production traffic". Say "production-style".
- "Sub-second answers". *Retrieval* is sub-second; full answers take about 2.5 s.
- "I fine-tuned the model". You didn't; it's RAG.
- "FAISS is a database". It's a library for vector search; persistence is my code.
- "Cosine similarity tells you whether something is true". It tells you about topic similarity.
- Any number you can't point to in the repository.

---

## 26. Questions to ask them

- "How do your teams evaluate LLM features before shipping: offline sets, online feedback, or both?"
- "Where does your product sit on the precision/recall trade-off: is a wrong answer or a refusal more costly to you?"
- "What does the path from prototype to production look like here: code review, CI, monitoring?"
- "What would a new engineer own in their first three months?"
