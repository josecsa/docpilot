from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from docpilot.ingest import build_chunks
from docpilot.retrieval.bm25 import tokenize

FIXTURES = Path(__file__).parent / "fixtures"


class HashingEmbedder:
    """Deterministic stand-in for a sentence-transformer: bag of hashed tokens.
    Lets the dense and hybrid code paths run in CI without downloading a model."""

    name = "hashing-test"
    dim = 64

    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for tok in tokenize(text):
                h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
                out[i, h % self.dim] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)


@pytest.fixture
def docs_root() -> Path:
    return FIXTURES / "docs"


@pytest.fixture
def chunks(docs_root):
    return build_chunks(docs_root, "https://kubernetes.io/docs", max_words=40, overlap=10)


@pytest.fixture
def embedder():
    return HashingEmbedder()
