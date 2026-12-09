# DocuMind — Interview questions & answers

Practise saying these out loud. Answers are short on purpose: say the headline, then go deeper only if asked.

---

## The 60-second pitch
> "DocuMind is a RAG-based document Q&A backend. Users upload PDFs or text files through a FastAPI REST API;
> the ingestion pipeline chunks them, embeds each chunk with a Sentence-Transformers model and indexes the vectors in
> FAISS. For a question, I retrieve the top-k most similar chunks, and if nothing is relevant enough I refuse without
> calling the LLM. Otherwise an LLM on Groq (gpt-oss-120b) answers from those passages only, with citations. Before
> the answer is served, I validate every sentence against the sources — semantic similarity plus exact checks for
> invented numbers and names — and if it's not grounded I don't serve it. On my evaluation set the same model without
> retrieval hallucinated on about 76–81% of questions; with DocuMind it was 0%, with every unanswerable question
> correctly refused. It has 53 pytest tests, runs in Docker, and CI runs lint, tests and a container smoke test on
> every push. Retrieval over 1,000 documents takes about 25 ms at p50."

---

## RAG fundamentals

**Q: What is RAG and why not just ask the LLM?**
Retrieval-Augmented Generation: search the user's documents, put the relevant passages into the prompt, and have the
LLM answer from them. LLMs don't know private or recent documents and will confidently invent answers; RAG gives
them evidence at query time without retraining.

**Q: RAG vs fine-tuning?**
Fine-tuning changes model weights — good for style/format/skills, expensive, and knowledge goes stale. RAG keeps
knowledge outside the model: update a document → answers change immediately, and every answer is traceable to a source.
For "answer questions about my documents", RAG is the right tool.

**Q: Walk me through what happens when I call `POST /query`.**
1. Pydantic validates the body (422 if invalid). 2. Embed the question with MiniLM. 3. FAISS returns top-k chunks
with cosine scores. 4. Relevance gate: if the best chunk scores < 0.15 (clearly off-topic), return `no_relevant_context`. 5. Build the
grounded prompt with numbered passages; Groq generates at temperature 0. 6. Grounding validator checks each
sentence. 7. Return answer + status + sources + grounding report + per-stage latency.

**Q: How did you choose chunk size and overlap?**
800 characters (~150–200 tokens) with 120 overlap. Smaller chunks match more precisely but lose context; larger chunks
blur several topics into one vector and waste prompt tokens. Overlap prevents losing sentences at boundaries. They're
config values, meant to be tuned against the eval set.

**Q: Why all-MiniLM-L6-v2?**
Standard, well-benchmarked baseline: 384 dimensions, 90 MB, fast on CPU, free and local (no per-call API cost or data
leaving the server). Upgrade path: bge-small/bge-base or e5 models for better retrieval quality — a one-line config change.

---

## FAISS / vector search

**Q: What does FAISS do?**
Stores vectors and finds the k nearest to a query vector quickly. I use `IndexFlatIP` — exact inner-product search —
wrapped in `IndexIDMap2` so each vector has my own ID and I can delete a document's vectors.

**Q: Why inner product and not L2 distance?**
I L2-normalise all vectors to length 1; then inner product equals cosine similarity, the standard metric for
sentence embeddings, and it gives an interpretable score I can threshold (the relevance gate).

**Q: Exact search won't scale. What would you do at 10M documents?**
Switch to an approximate index: IVF (cluster then search nearest clusters) or HNSW (graph-based), possibly with PQ
(product quantisation) to compress vectors. Or move to a managed vector DB (Qdrant, Pinecone, pgvector).
Flat search at our scale is ~1 ms, so approximate search would add complexity without benefit.

**Q: How do you get "sub-second retrieval at 1000+ documents"?**
Measured with `scripts/benchmark.py`: 1,000 docs → 1,719 chunks; p50 23 ms, p95 29 ms per query on a laptop CPU.
Most of that is embedding the question; the FAISS search itself is ~1 ms.

**Q: How is the index persisted?**
`faiss.write_index` for vectors + a JSON file for chunk text/metadata, saved after each ingest/delete and loaded at
startup. In Docker the storage directory is a volume.

**Q: What about concurrency?**
FastAPI runs sync endpoints in a thread pool, so the vector store guards writes with a re-entrant lock (RLock).
For multi-process/multi-instance scaling you'd move the index to a shared vector database.

---

## Hallucination & grounding (the most important section)

**Q: How did you reduce hallucinations?**
Three layers: (1) **relevance gate** — no relevant chunk → refuse without calling the LLM; (2) **grounded prompt** —
only use the passages, cite them, exact refusal string allowed; (3) **post-generation validation** — each answer
sentence must be semantically supported by a passage, and any number or named entity in it must literally appear
in the sources; otherwise the answer is replaced by a safe message and the sources are returned.

**Q: How did you *measure* the reduction?**
`scripts/evaluate.py`: a fictional-company corpus (so the model can't know the answers from training), 21 questions
— 15 answerable with expected facts, 6 unanswerable. The same Groq model runs as (a) no-retrieval baseline,
(b) raw RAG, (c) RAG + validation. An answer is "hallucinated" if it gives a wrong fact or answers an unanswerable
question instead of refusing. Results: baseline **76–81%** hallucination (varies between runs), DocuMind **0%** with
100% accuracy and 6/6 correct refusals. Caveats I state myself: 21 questions is small, raw RAG was already at 0% so
validation's value shows on adversarial cases (invented numbers/names), and I used the set to find bugs, so a held-out
set is the next step.

**Q: Did anything go wrong in the evaluation?**
Yes — the first run reported 33% hallucination for RAG, but reading the raw outputs showed the answers were correct:
the model used narrow no-break spaces ("180 kg") and 【1】-style citations, which broke my string-matching scorer
and made the validator see the "1" as an invented number. I added Unicode normalisation (NFKC) at the LLM boundary,
with unit tests using the model's exact outputs. Lesson: always inspect raw outputs before trusting a metric.

**Q: Why a fictional corpus?**
If the documents were about real, famous facts, the baseline could answer from training data and the comparison
would measure memorisation, not grounding.

**Q: Limitations of your validator?**
Embedding similarity measures *topic*, not *truth* — I found this when "TrolleyX was designed by Elon Musk" passed
the similarity check; that's why I added exact entity and number checks. It can still miss negations ("is not")
or wrong relations between entities that both appear in the text. The stricter upgrade is an NLI cross-encoder
that classifies entailment/contradiction per sentence, at some latency cost. The scoring in the evaluation is also
string-matching, so a small manual review of edge cases is part of the process.

**Q: What does the API return when it can't answer?**
`status: no_relevant_context` (refusal) or `status: ungrounded` (generated but failed validation) — never a silent guess.
The client can show the source passages instead.

---

## API design

**Q: Why FastAPI?**
Type-hint–driven validation via Pydantic, automatic OpenAPI docs, high performance (ASGI/Starlette), and easy testing
with TestClient and dependency overrides.

**Q: How do you validate requests?**
Pydantic schemas with constraints (`min_length`, `ge`/`le` ranges). Invalid requests are rejected with 422 before my
code runs, and I reshape the errors into my standard error format listing each bad field.

**Q: What's your error-handling strategy?**
A custom exception hierarchy — each class has an HTTP status and a stable machine-readable code — and global exception
handlers that produce one JSON shape. Unexpected errors are logged server-side and return a generic 500 so internals
don't leak.

**Q: Why is ingest idempotent?**
Document ID = SHA-256 of the file content, so re-uploading the same file doesn't duplicate chunks — safe for client retries.

**Q: Why a 409 for querying an empty index?**
The request is valid, but conflicts with the current state of the resource (nothing ingested yet); 409 Conflict
communicates that better than 400 or 404.

---

## Testing

**Q: How did you test something that depends on a neural network and an external LLM?**
Dependency injection: the service takes its embedding model and generator as constructor arguments. Tests inject a
deterministic hashing embedding and a fake generator, so 53 tests run offline in under a second. I separately ran a
smoke test with the real model, which is how I found the entity-hallucination gap.

**Q: Give an example of a bug your tests caught.**
`JSONResponse(status, body)` — Starlette's signature is `(content, status_code)`, so error responses crashed. 8 API
tests failed immediately; fixed with keyword arguments.

**Q: Unit vs integration tests here?**
Unit: loaders, chunker, vector store, validator, generators in isolation. Integration-style: the API tests drive the
full upload → query → delete flow through FastAPI's TestClient.

---

## Docker & deployment
See [03_DOCKER_GUIDE.md](03_DOCKER_GUIDE.md) §8 (live tour) and §9 (Q&A). Headlines: slim base, CPU-only torch, model baked in at build time,
non-root user, healthcheck, secrets via env at runtime, volume for the index, CI builds and smoke-tests the image.

**Q: How would you deploy it to AWS?**
Push the image to ECR (Elastic Container Registry), run it on ECS Fargate or an EC2 instance behind a load balancer,
`GROQ_API_KEY` from Secrets Manager, index on EFS/EBS — or swap FAISS for a managed vector DB when running several replicas.

---

## "What would you improve?"
1. Hybrid retrieval: BM25 keyword search + embeddings, fused with RRF (Reciprocal Rank Fusion).
2. A cross-encoder **re-ranker** on the top-20 before taking the top-4.
3. NLI-based grounding validation.
4. Streaming responses (Server-Sent Events) for lower perceived latency.
5. Auth (API keys/JWT) and per-user document isolation.
6. Async ingestion with a job queue for large PDFs; OCR for scanned PDFs.
7. A larger, human-labelled evaluation set and RAGAS-style metrics (faithfulness, answer relevance, context precision).
