# DocuMind — RAG-based Document Q&A Service

![CI](https://github.com/Ghostbird-07/DocuMind/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.10-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688)
![FAISS](https://img.shields.io/badge/vector%20index-FAISS-orange)

Upload documents (PDF, TXT, Markdown), ask questions, and get answers that are **grounded in — and validated
against — your sources**. DocuMind is a production-style backend built with **FastAPI**, **LangChain**,
**Sentence-Transformers** embeddings and a **FAISS** vector index, with **pytest** tests and **Docker**.

> New to the terms? Start with [docs/01_GLOSSARY.md](docs/01_GLOSSARY.md), then the step-by-step
> [build walkthrough](docs/02_WALKTHROUGH.md).

---

## How it works

```mermaid
flowchart LR
    subgraph Ingestion
        A[PDF / TXT / MD] --> B[Loader<br/>bytes → text]
        B --> C[Chunker<br/>800 chars, 120 overlap]
        C --> D[MiniLM embeddings<br/>384-d vectors]
        D --> E[(FAISS index<br/>+ chunk store)]
    end
    subgraph Query
        Q[Question] --> QE[Embed question]
        QE --> R[Top-k cosine search]
        E --> R
        R --> G{Relevant chunk?<br/>score ≥ 0.15}
        G -- no --> X[Refuse — LLM never called]
        G -- yes --> L[Groq gpt-oss-120b<br/>grounded prompt + citations]
        L --> V{Grounding check<br/>similarity + numbers + names}
        V -- grounded --> OK[Answer + sources]
        V -- not grounded --> U[Safe message + sources]
    end
```

**Three layers against hallucination**
1. **Relevance gate** — if even the best chunk is not similar enough to the question, DocuMind refuses *without
   calling the LLM*; otherwise the LLM receives all top-k chunks.
2. **Grounded prompt** — the model may only use the numbered passages, must cite them (`[1]`), and has an exact
   refusal phrase for "not in the documents".
3. **Post-generation validation** — every answer sentence must be semantically supported by a source passage, and every
   number and named entity in it must literally appear in the sources. Ungrounded answers are not served.

---

## Results

### Retrieval speed (measured, `python -m scripts.benchmark --docs 1000`)
| Corpus | Chunks | Retrieval p50 | Retrieval p95 |
|---|---|---|---|
| 1,000 documents | 1,719 | **23 ms** | **29 ms** |

Laptop CPU, all-MiniLM-L6-v2, exact `IndexFlatIP` search. Latency covers embedding the question + FAISS top-4 search.

### Hallucination: RAG vs no-retrieval baseline (`python -m scripts.evaluate`)
21 questions over a **fictional** company's documents (15 answerable, 6 unanswerable) — fictional so the model cannot
answer from its training data. Same model (`openai/gpt-oss-120b` on Groq, temperature 0) for all three systems.
An answer counts as *hallucinated* if it states a wrong fact or answers an unanswerable question instead of refusing.

| System | Hallucination rate | Accuracy (answerable) | Correct refusals |
|---|---|---|---|
| No-retrieval baseline | **76–81%** (two runs) | 0% | 2/6 |
| RAG (raw: retrieval + grounded prompt) | 0% | 100% | 6/6 |
| **DocuMind (RAG + relevance gate + validation)** | **0%** | **100%** | **6/6** |

**Reading these honestly**
- Retrieval is what removes the hallucinations: without the documents the model invented leave policies, warranty
  terms and security rules for a company that doesn't exist.
- On this set, raw RAG was already at 0%, so validation didn't change the outcome here. Its value is on adversarial
  answers: the unit tests and a real-model check show it rejects invented numbers and invented names.
- The set is small (21 questions) and was also used to find bugs, so treat it as a sanity check, not a benchmark.
  A larger, held-out question set is the next step.
- The baseline varies between runs (81% → 76%) even at temperature 0.

---

## Quickstart

### 1. Local (Python 3.10+)
```powershell
git clone https://github.com/Ghostbird-07/DocuMind.git
cd DocuMind
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # Linux/macOS: source .venv/bin/activate
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
pip install -r requirements.txt -r requirements-dev.txt
copy .env.example .env                # then paste your free key from https://console.groq.com/keys
uvicorn app.main:app --reload
```
Open **http://localhost:8000/** for a simple upload-and-ask page, or **http://localhost:8000/docs** for the interactive OpenAPI (Swagger) UI.
Full usage guide (browser, PowerShell, response fields, troubleshooting): [docs/06_HOW_TO_USE.md](docs/06_HOW_TO_USE.md).
No API key? Set `LLM_PROVIDER=extractive` in `.env` — answers are then the most relevant source sentences.

### 2. Docker
```powershell
copy .env.example .env                # add GROQ_API_KEY
docker compose up --build
```

---

## API

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Status, model info, index size |
| `POST` | `/documents` | Upload one or more files (multipart) → 201 |
| `GET` | `/documents` | List indexed documents |
| `DELETE` | `/documents/{document_id}` | Remove a document → 204 |
| `POST` | `/query` | Ask a question (grounded + validated) |
| `POST` | `/query/baseline` | Same LLM, no retrieval — for comparison |

```powershell
curl.exe -F "files=@data/sample_docs/employee_handbook.md" http://localhost:8000/documents
curl.exe -X POST http://localhost:8000/query -H "Content-Type: application/json" `
  -d '{\"question\": \"How many days of paid annual leave do employees get?\"}'
```

Example response (abridged, illustrative values):
```json
{
  "answer": "Every full-time employee receives 24 days of paid annual leave per calendar year [1].",
  "status": "answered",
  "sources": [{"filename": "employee_handbook.md", "chunk_index": 1, "score": 0.61, "text": "..."}],
  "grounding": {"score": 1.0, "is_grounded": true, "unsupported_sentences": []},
  "latency_ms": {"retrieval_ms": 21.4, "generation_ms": 310.2, "validation_ms": 18.9, "total_ms": 351.0}
}
```

Errors always share one shape, with a stable `code` and the right HTTP status:
```json
{"error": {"code": "UNSUPPORTED_FILE_TYPE", "message": "File type '.png' is not supported", "details": {"supported": [".md", ".pdf", ".txt"]}}}
```

---

## Testing & quality
```powershell
pytest            # 66 tests, offline, < 1 s (fake embedding + fake LLM via dependency injection)
ruff check .      # lint
```
CI (GitHub Actions) runs lint + tests, then builds the Docker image and smoke-tests `/health` on every push.

---

## Project structure
```
app/
  config.py            settings from env vars / .env
  schemas.py           Pydantic request/response models (→ OpenAPI)
  errors.py            exception hierarchy + structured error handlers
  ingestion/           loaders.py (PDF/TXT/MD), chunking.py
  embeddings.py        Sentence-Transformers via LangChain
  vectorstore.py       FAISS store: add / search / delete / save / load
  generation/          prompts.py, llm.py (Groq + extractive), grounding.py (validator)
  rag.py               orchestrator: retrieve → gate → generate → validate
  main.py              FastAPI app and routes
tests/                 pytest suite
scripts/               benchmark.py, evaluate.py
data/                  sample documents + evaluation questions
docs/                  glossary, walkthrough, Docker guide, interview Q&A, FAISS deep dive, how-to-use, web page
```

## Configuration
All settings are environment variables (see [.env.example](.env.example)): `GROQ_API_KEY`, `LLM_PROVIDER`,
`GROQ_MODEL`, `CHUNK_SIZE`, `CHUNK_OVERLAP`, `TOP_K`, `MIN_RELEVANCE`, `SUPPORT_THRESHOLD`, `MIN_GROUNDING_SCORE`,
`EMBEDDING_MODEL`, `INDEX_DIR`, `MAX_UPLOAD_MB`.

## Limitations & next steps
- Grounding validation is heuristic (similarity + exact number/entity checks); an NLI model would catch negations.
- Exact FAISS search is ideal up to ~10⁵–10⁶ vectors; beyond that use IVF/HNSW or a vector database.
- Scanned PDFs need OCR; there's no authentication or multi-tenant isolation yet.
- Ideas: hybrid BM25 + vector retrieval, cross-encoder re-ranking, streaming responses.
