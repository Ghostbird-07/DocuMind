# DocuMind Glossary — every term, explained

Read this top to bottom once. Each entry has: **what it stands for → what it is → why DocuMind uses it**.
The 🎤 lines are how you'd say it in an interview, in one breath.

---

## 1. The big ideas

### RAG — Retrieval-Augmented Generation
- **Retrieval** = *finding* relevant text in your documents.
- **Augmented** = *adding* that text to the prompt.
- **Generation** = an LLM *writing* the answer.

So RAG = "search first, then let the LLM answer using what you found."
Why: an LLM only knows what was in its training data (frozen at some date, and never your private PDFs).
RAG gives it your documents at question time — no retraining needed.

🎤 *"RAG retrieves the most relevant chunks of the user's documents with vector search and puts them in the prompt, so the LLM answers from evidence instead of from memory."*

### Q&A — Question and Answer
The service's job: user asks a question about their documents, gets an answer.

### LLM — Large Language Model
A neural network (a *Transformer*, see below) trained on huge amounts of text to predict the next token.
"Large" = billions of parameters (weights). Examples: Llama, GPT, Claude, Gemini.
DocuMind uses **gpt-oss-120b** (120 billion parameters) served by Groq. The model name is a config value
(`GROQ_MODEL`), so it can be swapped without code changes.

### Hallucination
When an LLM states something **fluent and confident but false or unsupported** — e.g. inventing a CEO's name,
a wrong year, a fake citation. It happens because the model generates *plausible* text, not *verified* text.
DocuMind fights it in 3 layers: relevance gate → grounded prompt → post-generation validation.

### Grounding / Grounded answer
An answer is **grounded** if every claim in it can be traced back to the source passages.
"Ungrounded" = contains claims the sources don't support.

### Token
The unit an LLM reads/writes. Roughly ¾ of an English word ("unbelievable" → "un", "believ", "able").
LLMs have a **context window** (max tokens per request) and APIs bill per token — another reason to send
only the top few chunks, not the whole document.

### Transformer
The neural-network architecture (Google, 2017, paper *"Attention Is All You Need"*) behind all modern LLMs and
embedding models. Its key idea, **self-attention**, lets every word look at every other word to understand context.

---

## 2. Retrieval: embeddings & vector search

### Embedding
A list of numbers (a **vector**) that represents the *meaning* of a text.
`"How do I reset my password?" → [0.12, -0.03, 0.88, …]` (384 numbers in our case).
Texts with similar meaning → vectors pointing in similar directions, **even with no shared words**.

🎤 *"An embedding maps text to a point in a high-dimensional space where distance reflects meaning."*

### Vector / Dimension
A vector is just an ordered list of numbers. Its **dimension** is how many numbers: MiniLM produces **384-dimensional** vectors.

### Semantic search vs keyword search
- **Keyword** (e.g. Ctrl+F, BM25): matches exact words. "car" won't find "automobile".
- **Semantic**: compares embeddings, so it matches *meaning*. "car" finds "automobile".

### Sentence-Transformers (SBERT — Sentence-BERT)
A Python library + family of models that produce embeddings for whole sentences/paragraphs.
**BERT** = *Bidirectional Encoder Representations from Transformers* (Google, 2018) — reads text in both directions.
SBERT fine-tunes BERT-style models so similar sentences get close vectors.

### all-MiniLM-L6-v2 (our embedding model)
- **MiniLM** = "Mini Language Model", a small distilled version of a big model (Microsoft).
- **L6** = 6 Transformer layers (BERT-base has 12) → fast on a CPU.
- **v2** = second version. **all-** = trained on "all" of 1 billion+ sentence pairs.
- Output: 384-dim vectors. Size ≈ 90 MB.
Why: the standard, well-benchmarked baseline for RAG; fast on CPU; free and runs locally (no API cost).

### Cosine similarity
Measures the **angle** between two vectors, ignoring their length.
`cos = (A·B) / (|A|·|B|)` → **1** = same direction (same meaning), **0** = unrelated, **−1** = opposite.
All "scores" in DocuMind responses are cosine similarities.

### Dot product / Inner product (IP)
`A·B = a1*b1 + a2*b2 + …`. **If both vectors have length 1, the inner product *is* the cosine similarity.**
That's why we normalise vectors and then use an inner-product index.

### L2 norm / L2 normalisation
- **L2 norm** = the ordinary (Euclidean) length of a vector: `√(a1² + a2² + …)`. ("L2" comes from the math family of *Lp norms*; p = 2.)
- **L2 normalisation** = divide the vector by its length so its length becomes exactly 1 (a "unit vector").
In code: `faiss.normalize_L2(matrix)`.

### FAISS — Facebook AI Similarity Search
An open-source C++ library (with Python bindings) from Meta (Facebook) AI Research for **fast nearest-neighbour
search over vectors**. You give it millions of vectors; for a query vector it returns the *k* most similar ones.

🎤 *"FAISS is our vector index: it stores chunk embeddings and returns the top-k most similar to the question embedding."*

### Vector store / Vector database
Something that stores vectors *plus* the text/metadata they came from, and supports similarity search.
Our `FaissVectorStore` = FAISS (vectors) + a Python dict (id → chunk text + metadata) + save/load to disk.
Bigger systems use Pinecone, Weaviate, Milvus, Qdrant, pgvector.

### IndexFlatIP
A FAISS index type: **Flat** = no compression, compares the query with *every* stored vector (exact / brute-force search);
**IP** = scores by Inner Product. Exact search is perfectly fast at our scale (tens of thousands of vectors → ~1 ms).

### IndexIDMap2
A FAISS wrapper that lets us attach **our own integer IDs** to vectors, and `remove_ids()` later — that's how
deleting a single document works. ("2" = the version that also supports reconstructing vectors by ID.)

### k-NN / top-k / ANN
- **k-NN** = *k-Nearest Neighbours*: find the k closest vectors.
- **top-k** = the k best results (DocuMind default k = 4).
- **ANN** = *Approximate* Nearest Neighbour: trades a tiny bit of accuracy for huge speed at millions+ of vectors.

### IVF, HNSW (what you'd use at larger scale)
- **IVF** = *Inverted File index*: clusters vectors, searches only the nearest clusters.
- **HNSW** = *Hierarchical Navigable Small World* graph: jumps through a multi-layer graph of neighbours.
Both are ANN indexes in FAISS. 🎤 *"At millions of vectors I'd move from IndexFlatIP to IVF or HNSW — same API."*

### SIMD — Single Instruction, Multiple Data
CPU instructions (AVX2 etc.) that do the same math on many numbers at once. It's why FAISS's "brute force" is still ~1 ms.

### Chunk / Chunking
Splitting a long document into small pieces (~800 characters here) before embedding.
Why: (1) one vector for a whole book is too vague to match a specific question; (2) we can only send a few
passages to the LLM. Each chunk gets its own vector.

### Chunk overlap
Consecutive chunks share some text (120 characters here) so a sentence cut at a boundary still appears whole in one chunk.

### RecursiveCharacterTextSplitter
LangChain's splitter. Tries to split on `"\n\n"` (paragraph) first, then `"\n"` (line), then `". "` (sentence),
then `" "` (word) — only falling back to a smaller separator when a piece is still too big. So chunks end at natural boundaries.

### Metadata
"Data about data": for each chunk we store `document_id`, `filename`, `chunk_index`. Used for citations,
filtering by document, and deletion.

### Relevance threshold (`min_relevance`)
If even the *best* chunk's cosine score is below 0.15, the question is about something not in the documents,
and we **refuse without calling the LLM**. Saves cost and prevents a guaranteed hallucination.

---

## 3. Generation

### Groq
A company that serves open-source LLMs (Llama etc.) extremely fast on custom chips called
**LPUs — Language Processing Units**. Free tier with an API key. (Not to be confused with *Grok*, xAI's chatbot.)

### gpt-oss-120b (our LLM)
OpenAI's **open-weight** model — the trained weights are published, so providers like Groq can host it.
**120b** = 120 billion parameters. It is a **MoE — Mixture of Experts** model: a small *router* network sends each
token to a few "expert" sub-networks, so only ~5B parameters do work per token → fast for its size.
Context window: 131,072 tokens.

> We started with Llama 3.3 70B; Groq retired it (API error **404 `model_not_found`**). Because the model name lives
> in config, switching was a one-line change — a concrete example of why configuration belongs outside the code.

### Model deprecation / retirement
Hosted LLM providers regularly retire old models. Production systems should keep the model name in config, handle
"model not found" errors gracefully (DocuMind turns them into HTTP 503), and re-run the evaluation after switching.

### Mojibake
Garbled text like `â€”` instead of `—`: bytes written in one encoding (UTF-8) read back as another (Windows-1252/ANSI).
Happened during this project when Windows PowerShell 5.1 rewrote UTF-8 files — fixed by restoring from Git.

### Prompt / System prompt / Human (user) message
- **Prompt** = the full text input to the LLM.
- **System message** = instructions that set the model's role and rules ("use ONLY the passages…").
- **Human/user message** = the actual question + the retrieved context.

### Prompt template (ChatPromptTemplate)
A prompt with placeholders — `{context}`, `{question}` — filled in at run time. Keeps prompts in one place and testable.

### Temperature
Randomness of the LLM's output. **0** = always pick the most likely next token → deterministic and factual.
Higher (0.7–1.0) = more creative/varied. For document Q&A we want **0**.

### Citation markers `[1]`, `[2]`
The prompt numbers the passages and asks the model to cite them, so users can verify each claim.

### Extractive vs Abstractive answering
- **Abstractive** = the LLM writes new sentences (Groq mode).
- **Extractive** = copy the best existing sentences from the sources (our offline `ExtractiveGenerator`, no API key needed).

### Baseline / No-retrieval baseline
The same LLM answering **without** any documents. Comparing RAG against it is how we *measure* the reduction in hallucination.

### NLI — Natural Language Inference
A model that decides if sentence B is *entailed by*, *contradicts*, or is *neutral to* sentence A. A stricter (but slower)
way to check grounding. We use embedding similarity + a number check instead — mention NLI as the "next improvement".

---

## 4. LangChain

### LangChain
An open-source Python framework for building LLM applications. Gives standard interfaces/building blocks:
`Document`, text splitters, `Embeddings`, chat models, prompt templates, output parsers, vector stores.
Why we use it: **swappability** — `ChatGroq` could become `ChatOpenAI` by changing one line; the fake test
models plug into the same interfaces.

### `Document` (langchain_core.documents)
A tiny object: `page_content` (the text) + `metadata` (a dict). Everything in the pipeline passes Documents around.

### `Embeddings` interface
Any class with `embed_documents(list_of_texts)` and `embed_query(text)`. Our real model (HuggingFaceEmbeddings)
and the test fake (HashingEmbeddings) both implement it — the rest of the code can't tell them apart.

### HuggingFaceEmbeddings / Hugging Face
**Hugging Face** = the "GitHub of ML models" (huggingface.co), where MiniLM is hosted. `HuggingFaceEmbeddings`
(package `langchain-huggingface`) downloads the model once and runs it locally with Sentence-Transformers.

### ChatGroq (`langchain-groq`)
LangChain's chat-model class that talks to the Groq API.

### LCEL — LangChain Expression Language
The `|` (pipe) syntax that chains components: `prompt | llm | StrOutputParser()`.
Read it like a Unix pipe: fill the prompt → send to the LLM → take the message's text as a string.
Each piece is a **Runnable** (has `.invoke()`), so the whole chain is too.

### StrOutputParser
Converts the LLM's message object into a plain Python string.

### Runnable / RunnableLambda
Runnable = LangChain's universal "thing you can `.invoke()`". `RunnableLambda` wraps a normal Python function
as a Runnable — our tests use it as a fake LLM to capture exactly what prompt was sent.

---

## 5. The web API

### API — Application Programming Interface
A defined way for programs to talk to each other. Our API = the set of URLs (endpoints) other programs call.

### HTTP — HyperText Transfer Protocol
The request/response protocol of the web. A request has a **method**, a **URL/path**, **headers**, optional **body**.

### HTTP methods (verbs)
`GET` = read, `POST` = create/submit, `DELETE` = remove (also `PUT`/`PATCH` = update).

### REST — REpresentational State Transfer
A style for designing APIs around **resources** (nouns) and HTTP verbs:
`POST /documents` (upload), `GET /documents` (list), `DELETE /documents/{id}` (remove), `POST /query` (ask).
Stateless: each request carries everything needed.

### Endpoint / Route / Path parameter
An endpoint = one method + path, e.g. `DELETE /documents/{document_id}`. `{document_id}` is a **path parameter**.

### JSON — JavaScript Object Notation
The text format the API speaks: `{"question": "What is the leave policy?", "top_k": 4}`.

### Multipart form-data
The HTTP body format used for **file uploads** (`POST /documents`). Needs the `python-multipart` package.

### HTTP status codes used in DocuMind
| Code | Name | When DocuMind returns it |
|---|---|---|
| 200 | OK | successful query/list |
| 201 | Created | documents uploaded |
| 204 | No Content | document deleted (nothing to return) |
| 404 | Not Found | deleting an unknown document id |
| 409 | Conflict | querying before any document is uploaded |
| 413 | Payload Too Large | file over the size limit |
| 415 | Unsupported Media Type | e.g. uploading a .png |
| 422 | Unprocessable Entity | request JSON fails validation (e.g. empty question) |
| 500 | Internal Server Error | an unexpected bug (details logged, hidden from client) |
| 503 | Service Unavailable | the LLM provider is down / key missing |
Rule of thumb: **2xx = success, 4xx = client's fault, 5xx = server's fault.**

### FastAPI
A modern Python web framework. You write normal functions with type hints; FastAPI turns them into endpoints,
**validates inputs with Pydantic**, and **auto-generates OpenAPI docs**. Fast because it's built on ASGI (Starlette).

### ASGI — Asynchronous Server Gateway Interface
The standard interface between Python async web apps and web servers (successor to WSGI, *Web Server Gateway Interface*).

### Uvicorn
The ASGI **server** that actually listens on a port and runs the FastAPI app. `uvicorn app.main:app` =
"in module `app/main.py`, run the object called `app`".

### OpenAPI / Swagger UI
**OpenAPI** = a standard machine-readable description (JSON) of an API: every endpoint, parameter, schema, error.
FastAPI generates it at `/openapi.json`. **Swagger UI** = the interactive web page at `/docs` built from it,
where you can try every endpoint in the browser. (OpenAPI used to be called "Swagger".)

### Pydantic / schema / validation
**Pydantic** = Python library that validates data against classes with type hints.
A **schema** = the declared shape of data (`question: str, min_length=3`). If a request doesn't match,
FastAPI rejects it with **422** *before our code runs*. This is "schema-based request validation".

### Structured error handling
Every error response has the same JSON shape: `{"error": {"code", "message", "details"}}` with a stable
machine-readable `code` (e.g. `UNSUPPORTED_FILE_TYPE`) and the correct HTTP status. Clients can rely on it.

### Lifespan
FastAPI hook that runs code **once at startup/shutdown**. We load the 90 MB embedding model there — not per request.

### Dependency injection (DI)
Instead of a class creating its own dependencies, they're **passed in** (`RAGService(embeddings=..., generator=...)`).
Production passes real ones; tests pass fakes. Makes code testable and swappable.

### Thread pool / Lock / RLock
FastAPI runs normal `def` endpoints in a **thread pool** (several requests at once). Two uploads at the same
time could corrupt the index, so writes take a **lock**. **RLock** = *re-entrant* lock: the same thread may
acquire it again without dead-locking itself.

### Idempotent
Doing it twice has the same effect as doing it once. Uploading the same file twice doesn't duplicate chunks,
because the document ID is a hash of the file content.

### Hash / SHA-256
A **hash function** turns any data into a fixed-size fingerprint; identical input → identical output.
**SHA-256** = *Secure Hash Algorithm, 256-bit*. We use the first 16 hex characters of the file's SHA-256 as its document ID.

### Latency / p50 / p95
**Latency** = time to answer one request. **p50** (median) = half the requests are faster than this;
**p95** = 95% are faster (the "slow tail"). We report both in the benchmark.

---

## 6. Files, encodings, config

### PDF / TXT / MD
- **PDF** = *Portable Document Format* — read with the `pypdf` library.
- **TXT** = plain text. **MD** = *Markdown* (plain text with `#` headings, `**bold**`).

### UTF-8 / Latin-1 (encodings)
Files are bytes; an **encoding** says how bytes map to characters. **UTF-8** = *Unicode Transformation Format,
8-bit* — the universal standard. **Latin-1** (ISO-8859-1) maps every byte to *some* character, so it never fails — our fallback.

### Regex — Regular Expression
A mini-language for text patterns. `r"\d+"` = "one or more digits". Used to split sentences and find numbers.

### Environment variable / `.env` file
Settings passed to a program from outside its code (`GROQ_API_KEY=...`). A `.env` file holds them locally and
is **git-ignored** so secrets never reach GitHub. `.env.example` shows which variables exist (without values).

### 12-factor app
A well-known set of 12 principles for cloud services (Heroku, 2011). Factor III: *"store config in the environment"* —
same code/image everywhere, only env vars differ.

### pydantic-settings
Reads our `Settings` class fields from env vars / `.env`, with type checking (e.g. rejects `TOP_K=abc`).

---

## 7. Python tooling

### venv — virtual environment
A private folder (`.venv/`) with its own Python + libraries for one project, so projects don't break each other.

### pip / PyPI
**pip** = *Pip Installs Packages*, Python's package installer. **PyPI** = *Python Package Index* (pypi.org), where packages live.

### requirements.txt
The list of exact library versions (`fastapi==0.x.y`) so anyone (or Docker) installs the same set.

### PyTorch (torch)
Meta's deep-learning library; Sentence-Transformers runs MiniLM on it. **CPU** build ≈ 200 MB vs **CUDA** (NVIDIA GPU) build ≈ 2 GB.

### CPU / GPU / CUDA
**CPU** = *Central Processing Unit*; **GPU** = *Graphics Processing Unit* (great at parallel math);
**CUDA** = *Compute Unified Device Architecture*, NVIDIA's GPU programming platform. MiniLM is small enough for CPU.

### NumPy
*Numerical Python* — fast arrays/matrices. FAISS takes NumPy `float32` matrices.

### float32
32-bit floating-point numbers. FAISS requires them (half the memory of Python's default 64-bit floats).

### pyproject.toml
The modern single config file for a Python project (metadata + settings for pytest, ruff…). **TOML** = *Tom's Obvious, Minimal Language*.

### Ruff / linting
**Linting** = automatically checking code for bugs/style issues without running it. **Ruff** = a very fast Python linter written in Rust.

---

## 8. Testing

### Unit test / pytest
A **unit test** checks one small piece (a function/class) in isolation. **pytest** = Python's most popular test
framework: any function named `test_*` with `assert` statements is a test.

### Fixture
A pytest function that **prepares something tests need** (a fake model, a service, an HTTP client) and hands it
to any test that names it as a parameter. Defined in `tests/conftest.py`.

### Fake / Mock / Stub
Stand-ins for real dependencies. Our **fakes**: `HashingEmbeddings` (instead of the 90 MB model) and
`FakeGenerator` (instead of Groq). They make tests **fast, offline, deterministic**.

### Parametrize
`@pytest.mark.parametrize` runs the same test with several inputs (we test 3 different invalid requests in one test).

### TestClient
FastAPI's in-process HTTP client — sends real HTTP requests to the app without starting a server.

### Integration test vs unit test
Unit = one component; integration = several together (our API tests run the full upload → query → delete flow).

---

## 9. DevOps (Docker, Git, CI)

### Docker
A tool that packages an app + its runtime + libraries + OS layer into an **image** that runs identically everywhere.
🎤 *"Docker removes 'works on my machine': the image carries everything the service needs."*

### Image / Container / Dockerfile / Layer
- **Dockerfile** = the recipe (build instructions).
- **Image** = the built, read-only result.
- **Container** = a running instance of an image (an isolated process).
- **Layer** = each Dockerfile instruction produces a cached layer; unchanged layers are reused → fast rebuilds.

### Container vs Virtual Machine (VM)
A **VM** emulates a whole computer with its own OS kernel (heavy, GBs, minutes to boot). A **container** shares
the host's kernel and isolates only the process (light, MBs, starts in seconds).

### Volume
A folder stored outside the container, so data (our FAISS index) survives when the container is deleted/recreated.

### Port mapping (`-p 8000:8000`)
"Forward port 8000 on my laptop to port 8000 inside the container."

### Docker Compose
A YAML file (`docker-compose.yml`) describing how to run one or more containers (ports, env, volumes), started with `docker compose up`.
**YAML** = *YAML Ain't Markup Language*, a human-friendly config format.

### Docker Desktop / WSL2
**Docker Desktop** = Docker's app for Windows/Mac. Containers need a **Linux kernel**, so on Windows it runs them inside
**WSL2** — *Windows Subsystem for Linux, version 2* — a lightweight real Linux kernel built into Windows.

### Kernel
The core of an operating system that manages CPU, memory and devices. Containers share the host's kernel.

### Git / GitHub / commit / repo / push
- **Git** = version-control system tracking every change to code.
- **Repository (repo)** = a project tracked by Git. **Commit** = a saved snapshot with a message.
- **GitHub** = website hosting Git repos. **Push** = upload local commits to GitHub.
- **gh** = GitHub's official **CLI** (*Command-Line Interface*) — creates repos etc. from the terminal.

### CI/CD — Continuous Integration / Continuous Delivery (or Deployment)
- **CI** = every push automatically runs tests/lint/build, catching breakage immediately.
- **CD** = automatically shipping passing builds to an environment.
We use **GitHub Actions** (GitHub's CI service, configured by YAML in `.github/workflows/`) to run pytest, ruff and the Docker build on every push.

### winget / UAC
- **winget** = *Windows Package Manager* — installs apps from the command line (we used it for Docker Desktop).
- **UAC** = *User Account Control* — the Windows "allow this app to make changes?" admin prompt.

---

## 10. Words from the demo documents
- **AMR** = *Autonomous Mobile Robot* (the fictional TrolleyX).
- **lidar** = *Light Detection and Ranging* — laser distance sensor.
- **A\*** ("A-star") = a shortest-path search algorithm.
- **ISO** = *International Organization for Standardization*; ISO 3691-4 = safety standard for driverless industrial trucks.
- **LiFePO4** = lithium iron phosphate battery chemistry. **IST** = Indian Standard Time.
- **MFA** = *Multi-Factor Authentication*. **VPN** = *Virtual Private Network*. **USB** = *Universal Serial Bus*.
