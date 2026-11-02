"""Dense retrieval: an embedder plus a vector store (in memory or PostgreSQL + pgvector)."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Protocol

import numpy as np

from docpilot.retrieval.base import Hit

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
# bge models are trained with an instruction prefix on the query side only.
QUERY_PREFIXES = {
    "BAAI/bge-small-en-v1.5": "Represent this sentence for searching relevant passages: ",
    "BAAI/bge-base-en-v1.5": "Represent this sentence for searching relevant passages: ",
}


class Embedder(Protocol):
    name: str
    dim: int

    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str = DEFAULT_MODEL, batch_size: int = 64):
        from sentence_transformers import SentenceTransformer  # optional dependency

        self.name = model_name
        self.model = SentenceTransformer(model_name)
        # renamed in sentence-transformers 6; keep working with 3.x to 5.x
        get_dim = getattr(self.model, "get_embedding_dimension", None)
        get_dim = get_dim or self.model.get_sentence_embedding_dimension
        self.dim = int(get_dim())
        self.batch_size = batch_size
        self.query_prefix = QUERY_PREFIXES.get(model_name, "")

    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        if is_query and self.query_prefix:
            texts = [self.query_prefix + t for t in texts]
        vectors = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=len(texts) > 1000,
        )
        return np.asarray(vectors, dtype=np.float32)


def normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.where(norms == 0, 1, norms)


class InMemoryVectorStore:
    def __init__(self):
        self.ids: list[str] = []
        self.matrix = np.zeros((0, 0), dtype=np.float32)

    def add(self, ids: list[str], vectors: np.ndarray) -> None:
        vectors = normalize(np.asarray(vectors, dtype=np.float32))
        self.matrix = vectors if not self.ids else np.vstack([self.matrix, vectors])
        self.ids.extend(ids)

    def search(self, vector: np.ndarray, k: int = 10) -> list[Hit]:
        if not self.ids:
            return []
        scores = self.matrix @ normalize(vector.reshape(1, -1))[0]
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [Hit(self.ids[i], float(scores[i])) for i in top]


class DenseRetriever:
    def __init__(self, embedder: Embedder, store):
        self.embedder = embedder
        self.store = store

    def search(self, query: str, k: int = 10) -> list[Hit]:
        vector = self.embedder.encode([query], is_query=True)[0]
        return self.store.search(vector, k)


def embed_with_cache(
    embedder: Embedder, ids: list[str], texts: list[str], cache_dir: Path
) -> np.ndarray:
    """Embedding 14k chunks takes minutes on CPU; cache by model and corpus content."""
    digest = hashlib.sha256()
    digest.update(embedder.name.encode())
    for chunk_id, text in zip(ids, texts):
        digest.update(chunk_id.encode())
        digest.update(text.encode())
    path = Path(cache_dir) / f"emb-{digest.hexdigest()[:16]}.npy"
    if path.exists():
        return np.load(path)
    vectors = embedder.encode(texts)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, vectors)
    return vectors
