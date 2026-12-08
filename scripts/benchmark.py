"""Scale benchmark: index N documents with the REAL embedding model and
measure semantic-retrieval latency.

Usage:
    python -m scripts.benchmark --docs 1000 --queries 200

The synthetic documents are generated from templates so every run is
reproducible (fixed random seed) and needs no download besides the model.
"""

import argparse
import random
import statistics
import time

from app.config import get_settings
from app.embeddings import build_embeddings
from app.ingestion import Chunker
from app.ingestion.loaders import load_document
from app.vectorstore import FaissVectorStore

TOPICS = [
    "battery",
    "warehouse",
    "navigation",
    "lidar",
    "safety",
    "payroll",
    "leave",
    "security",
    "firmware",
    "maintenance",
    "invoice",
    "shipping",
    "inventory",
    "network",
    "camera",
]
VERBS = ["inspect", "replace", "calibrate", "approve", "audit", "monitor", "update", "configure"]


def make_document(i: int, rng: random.Random) -> str:
    paragraphs = []
    for _ in range(rng.randint(3, 6)):
        t1, t2 = rng.sample(TOPICS, 2)
        paragraphs.append(
            f"Document {i} section on {t1}. Teams must {rng.choice(VERBS)} the {t1} system every "
            f"{rng.randint(2, 90)} days. The {t2} team reviews {t1} reports and escalates issues within "
            f"{rng.randint(1, 48)} hours. Records about {t1} and {t2} are kept "
            f"for {rng.randint(1, 10)} years."
        )
    return "\n\n".join(paragraphs)


def percentile(values: list[float], p: float) -> float:
    values = sorted(values)
    return values[min(len(values) - 1, int(round(p / 100 * (len(values) - 1))))]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--docs", type=int, default=1000)
    parser.add_argument("--queries", type=int, default=200)
    parser.add_argument("--k", type=int, default=4)
    args = parser.parse_args()

    settings = get_settings()
    rng = random.Random(42)
    embeddings = build_embeddings(settings.embedding_model)
    chunker = Chunker(settings.chunk_size, settings.chunk_overlap)
    store = FaissVectorStore(embeddings)

    print(f"Generating and chunking {args.docs} documents ...")
    chunks = []
    for i in range(args.docs):
        doc = load_document(f"doc_{i}.txt", make_document(i, rng).encode(), f"doc{i}")
        chunks.extend(chunker.split(doc))

    t = time.perf_counter()
    store.add(chunks)
    ingest_s = time.perf_counter() - t
    print(f"Indexed {len(chunks)} chunks in {ingest_s:.1f}s ({len(chunks) / ingest_s:.0f} chunks/s on CPU)")

    store.search("warmup query")  # first call has one-off overhead
    latencies = []
    for _ in range(args.queries):
        q = f"How often should the {rng.choice(TOPICS)} system be {rng.choice(VERBS)}d?"
        t = time.perf_counter()
        store.search(q, k=args.k)
        latencies.append((time.perf_counter() - t) * 1000)

    print(f"\nRetrieval latency over {args.queries} queries (embed query + FAISS top-{args.k} search):")
    print(
        f"  mean {statistics.mean(latencies):.1f} ms | p50 {percentile(latencies, 50):.1f} ms | "
        f"p95 {percentile(latencies, 95):.1f} ms | max {max(latencies):.1f} ms"
    )


if __name__ == "__main__":
    main()
