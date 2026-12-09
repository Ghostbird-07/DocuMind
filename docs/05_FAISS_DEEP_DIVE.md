# How a FAISS search works — step by step (with real output)

Every number below came from running a demo on this project's real documents and the real
all-MiniLM-L6-v2 model on a laptop CPU. Terms → [01_GLOSSARY.md](01_GLOSSARY.md).

---

## The idea in one paragraph
Every chunk of text is turned into a **vector**: 384 numbers describing its meaning. FAISS (*Facebook AI Similarity
Search*) stores those vectors. To answer a question, we turn the question into a vector too, and FAISS finds the stored
vectors that **point in the most similar direction**. The text behind those vectors is what we hand to the LLM.

```
 question ─► embed (384 numbers) ─► normalise (length 1) ─► dot product with every stored vector ─► keep top-k ─► ids ─► chunk text
```

---

## Step 1 — Ingest: build the index
```
chunks added: 8  ids given: [0, 1, 2, 3, 4, 5, 6, 7]
index type: IndexIDMap2 wrapping IndexFlatIP
index.ntotal (vectors stored) = 8, index.d (dimensions) = 384
memory for vectors = 8 x 384 x 4 bytes = 12288 bytes
stored vector #0 (first 8 of 384 numbers): [-0.0465 -0.0509 -0.0205 -0.0852  0.0058 -0.0941 -0.0312  0.0292]
length (L2 norm) of every stored vector: [1. 1. 1. 1. 1. 1. 1. 1.]
```
- The 3 sample documents became **8 chunks → 8 vectors**, ids 0–7.
- **`IndexFlatIP`** stores the raw vectors in one big array ("flat" = no compression, no clustering) and scores by
  **inner product (IP)**. **`IndexIDMap2`** wraps it so each vector carries *our* id (needed to delete a document).
- Each number is a **float32** (4 bytes) → 384 × 4 = **1,536 bytes per chunk**. 1 million chunks ≈ 1.5 GB of RAM.
- The individual numbers mean nothing on their own to a human; meaning lives in the *direction* of the whole vector.
- Every stored vector has **length exactly 1** — we L2-normalise before adding (see Step 3).

## Step 2 — Embed the question
```
question: "How long does the robot's battery last?"
vector: 384 numbers, first 8: [-0.0006  0.0493 -0.0291  0.0335  0.0277 -0.0321 -0.0261  0.0289]  (took 22.6 ms)
```
The **same model** that embedded the chunks embeds the question — so both live in the same 384-dimensional space.
(Mixing models would be like comparing GPS coordinates with postcodes.) This took **22.6 ms — the slowest part of
retrieval** (a neural-network forward pass on the CPU).

## Step 3 — L2-normalise
```
length before: 1.000000
length after : 1.000000
```
**L2 normalisation** divides a vector by its length (`√(x₁² + x₂² + … + x₃₈₄²)`) so the length becomes 1.
Here it was *already* 1, because we asked Sentence-Transformers for normalised embeddings
(`normalize_embeddings=True`). `FaissVectorStore` normalises again anyway — **defensive design**: if someone swaps in
an embedding model that doesn't normalise, cosine scores stay correct.

**Why length 1 matters:** the inner (dot) product is `A·B = |A|·|B|·cos θ`. If |A| = |B| = 1 it becomes
**A·B = cos θ** — pure *direction* similarity, ignoring length. So `IndexFlatIP` returns **cosine similarity**.

## Step 4 — Flat search: compare with EVERY vector
```
  id 0: dot = 0.3185   employee_handbook.md chunk 0
  id 1: dot = 0.2994   employee_handbook.md chunk 1
  id 2: dot = 0.1297   employee_handbook.md chunk 2
  id 3: dot = 0.3100   it_security_policy.txt chunk 0
  id 4: dot = 0.1478   it_security_policy.txt chunk 1
  id 5: dot = 0.4559   trolleyx_product_manual.md chunk 0    ← highest
  id 6: dot = 0.1979   trolleyx_product_manual.md chunk 1
  id 7: dot = 0.3762   trolleyx_product_manual.md chunk 2
```
This is literally what "flat" (exact, brute-force) search does: one dot product per stored vector —
384 multiplications + 384 additions each. I computed it by hand with NumPy (`stored @ question`), a single
**matrix–vector multiplication**. FAISS does the same in optimised C++ using **SIMD** (*Single Instruction, Multiple
Data* — CPU instructions that multiply 8–16 numbers at once) and **BLAS** (*Basic Linear Algebra Subprograms*, the
fast matrix-math library) for batches.

Note that the scores are not 0 for "unrelated" chunks — typical MiniLM scores for unrelated text are ~0.0–0.3.
DocuMind's relevance gate is therefore low (0.15): it only rejects clearly off-topic questions (measured ≤ 0.11).

## Step 5 — Keep the top-k
```
scores: [0.4559 0.3762 0.3185]
ids   : [5 7 0]   (FAISS search took 6.077 ms)
matches our manual top-3? True
```
`index.search(query, k=3)` returns **two arrays**: the k best **scores** (sorted high → low) and their **ids**.
FAISS keeps a small **heap** (a data structure that always knows the current k-th best) while scanning, so it never
sorts all N scores — cost O(N·d) for the dot products, O(N·log k) for the selection (**O(…)** = *Big-O*, how cost
grows with size; N = vectors, d = 384).
✅ FAISS's answer **exactly equals** our hand calculation — there is no magic, just fast arithmetic.
(The 6 ms here is mostly one-off call overhead; the arithmetic for 8 vectors takes microseconds. In the 1,000-document
benchmark the whole retrieval was ~23 ms, almost all of it the question embedding from Step 2.)

## Step 6 — Map ids back to text
```
  id 5 (0.456): '# TrolleyX AMR - Product Manual\n\nTrolleyX is the autonomous mobile robot (AMR) built by ...'
  id 7 (0.376): '## Maintenance\n\nThe drive wheels must be inspected every 500 operating hours and ...'
  id 0 (0.318): '# Quillfeather Robotics - Employee Handbook (2025 edition)\n\nQuillfeather Robotics is a ...'
```
**FAISS only stores numbers.** It has no idea what text a vector came from. `FaissVectorStore` keeps a Python dict
`id → Document(text, metadata)` next to the index; after the search we look the ids up. The top hit (id 5) is the
manual's first chunk, which contains the battery spec ("about 9 hours"). The LLM then reads these passages.

## Step 7 — Edge case: asking for more than exists
```
ids: [ 5  7  0  3  1  6  4  2 -1 -1]
```
Asked for 10, only 8 exist → FAISS pads with **-1**. `FaissVectorStore.search` skips `-1`; a unit test
(`test_k_larger_than_index_is_safe`) covers this.

## Step 8 — What "similar" really means (and its limits)
Each sentence compared with the question *"How long does the robot's battery last?"*:
```
  0.583  The battery gives about 9 hours of continuous operation.
  0.417  Energy pack runtime is roughly nine hours.            ← no shared keywords, still clearly related
  0.898  How long does the robot's battery last for annual leave?   ← nonsense, but copies the wording
  0.214  Employees receive 24 days of paid annual leave.       ← unrelated
```
- ✅ **Semantic matching works:** "energy pack runtime" shares no words with "battery last" but scores **2×** the
  unrelated sentence. Keyword search (Ctrl+F, BM25) would score it 0.
- ⚠️ **Surface wording still dominates:** a nonsense sentence that *repeats the question* scores highest of all (0.898).
  Embeddings measure "talks about the same things in similar words", **not truth or relevance**.
  This is why DocuMind doesn't trust retrieval alone: the LLM must answer only from the passages, and the grounding
  validator checks the answer afterwards. It's also why a **re-ranker** (a cross-encoder that reads question and
  passage *together*) is a standard upgrade.

## Step 9 — Scale: when does exact search stop being enough?
Random 384-d vectors, 20 searches each, same laptop:
```
     10,000 vectors (15 MB):      1.66 ms/query
    100,000 vectors (154 MB):    20.71 ms/query
  1,000,000 vectors (1,536 MB): 227.84 ms/query
  IVF (1000 clusters, search 10):  4.45 ms/query  (train+add took 7.9s)
  IVF recall@4 vs exact: 30.5%
```
- **Flat search grows linearly**: 10× the vectors → ~10× the time. At DocuMind's scale (thousands of chunks) it's
  ~1 ms — no reason to use anything else.
- **IVF — Inverted File index** — is the classic **ANN** (*Approximate Nearest Neighbour*) index:
  1. **train**: k-means clustering finds 1,000 cluster centres ("centroids");
  2. **add**: each vector is filed under its nearest centroid (the "inverted file" = list of vectors per cluster);
  3. **search**: compare the query with the 1,000 centroids, then only scan the `nprobe` = 10 closest clusters
     (~1% of the data) → **51× faster** (228 → 4.5 ms).
- **The price is recall.** **recall@4** = what fraction of the *true* top-4 the approximate index also returned.
  Here it was only **30.5%** — but this is the **worst case**: uniformly random vectors have no cluster structure, and in
  384 dimensions all random points are almost equally far apart, so "nearest neighbours" are essentially arbitrary.
  Real embeddings are strongly clustered (topics), where IVF recall is far higher; you tune `nprobe` (more clusters
  searched → higher recall, slower). *Always measure recall on your own data before switching.*
- Other options: **HNSW** (*Hierarchical Navigable Small World*, a multi-layer neighbour graph — high recall, more
  memory) and **PQ** (*Product Quantization* — compresses vectors ~10–30× to fit billions in RAM, at some accuracy cost).

---

## Interview answers
- **"How does your vector search work?"** — I embed the question with the same Sentence-Transformer as the chunks,
  L2-normalise it, and FAISS `IndexFlatIP` computes its inner product with every stored vector — which equals cosine
  similarity for unit vectors — and returns the top-k scores and ids; I map ids back to chunk text.
- **"Why exact search?"** — At thousands of chunks it's ~1 ms and has perfect recall. Measured: 10k vectors 1.7 ms,
  100k 21 ms, 1M 228 ms per query on a laptop. Beyond ~10⁵–10⁶ I'd switch to IVF or HNSW and tune recall vs latency.
- **"What's the bottleneck?"** — Embedding the question (~22 ms on CPU), not the FAISS search.
- **"Limits of embedding similarity?"** — It's topical: in my test, a nonsense sentence repeating the question's words
  outscored the true answer. So I gate on relevance, constrain the LLM to the passages and validate the output;
  a cross-encoder re-ranker would be the next improvement.
- **"How do you delete a document?"** — `IndexIDMap2` attaches my own ids; I collect that document's chunk ids and call
  `remove_ids`, then drop them from the id → text dict.
