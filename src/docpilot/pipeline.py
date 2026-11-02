"""Builds retrievers from a chunk file. Shared by the CLI, the evaluation and the API."""

from __future__ import annotations

from pathlib import Path

from docpilot.ingest.chunker import Chunk
from docpilot.retrieval.base import Retriever
from docpilot.retrieval.bm25 import BM25Index
from docpilot.retrieval.dense import (
    DEFAULT_MODEL,
    DenseRetriever,
    Embedder,
    InMemoryVectorStore,
    SentenceTransformerEmbedder,
    embed_with_cache,
)
from docpilot.retrieval.hybrid import HybridRetriever

AVAILABLE = ("bm25", "dense", "hybrid")


def build_retrievers(
    chunks: list[Chunk],
    names: list[str],
    model: str = DEFAULT_MODEL,
    cache_dir: Path = Path("data/cache"),
    embedder: Embedder | None = None,
    database_url: str | None = None,
) -> dict[str, Retriever]:
    unknown = set(names) - set(AVAILABLE)
    if unknown:
        raise ValueError(f"unknown retrievers {sorted(unknown)}; choose from {AVAILABLE}")

    ids = [c.chunk_id for c in chunks]
    texts = [c.indexed_text for c in chunks]
    out: dict[str, Retriever] = {}

    bm25 = None
    if {"bm25", "hybrid"} & set(names):
        bm25 = BM25Index().fit(ids, texts)

    dense = None
    if {"dense", "hybrid"} & set(names):
        embedder = embedder or SentenceTransformerEmbedder(model)
        if database_url:
            from docpilot.retrieval.pgvector_store import PgVectorStore

            store = PgVectorStore(database_url, embedder.dim)
            if store.count() != len(ids):
                store.clear()
                store.add(ids, embed_with_cache(embedder, ids, texts, cache_dir))
        else:
            store = InMemoryVectorStore()
            store.add(ids, embed_with_cache(embedder, ids, texts, cache_dir))
        dense = DenseRetriever(embedder, store)

    for name in names:
        if name == "bm25":
            out[name] = bm25
        elif name == "dense":
            out[name] = dense
        elif name == "hybrid":
            out[name] = HybridRetriever([bm25, dense])
    return out
