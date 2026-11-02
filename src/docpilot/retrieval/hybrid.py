"""Hybrid retrieval with Reciprocal Rank Fusion (Cormack et al., 2009).

RRF uses ranks, not raw scores, so BM25 scores (unbounded) and cosine similarities
(bounded) can be fused without any calibration.
"""

from __future__ import annotations

from collections import defaultdict

from docpilot.retrieval.base import Hit, Retriever


def reciprocal_rank_fusion(rankings: list[list[Hit]], k: int = 60) -> list[Hit]:
    fused: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            fused[hit.chunk_id] += 1.0 / (k + rank)
    return [Hit(cid, score) for cid, score in sorted(fused.items(), key=lambda x: -x[1])]


class HybridRetriever:
    def __init__(self, retrievers: list[Retriever], candidates: int = 50, rrf_k: int = 60):
        self.retrievers = retrievers
        self.candidates = candidates
        self.rrf_k = rrf_k

    def search(self, query: str, k: int = 10) -> list[Hit]:
        rankings = [r.search(query, self.candidates) for r in self.retrievers]
        return reciprocal_rank_fusion(rankings, self.rrf_k)[:k]
