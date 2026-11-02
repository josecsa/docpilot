"""Okapi BM25 over chunks, implemented with NumPy and sparse postings (no extra dependency)."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

import numpy as np

from docpilot.retrieval.base import Hit

_TOKEN = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*")

# Small English stop list; technical words ("pod", "node", "service") are kept on purpose.
STOPWORDS = frozenset(
    """a an and are as at be but by can do does for from how i if in into is it its of on or
    that the their then there these this to was what when where which who why will with you
    your my me we our should could would""".split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase tokens; keeps compound identifiers like `kube-proxy` or `spec.replicas`
    and also emits their parts so `kube-proxy` matches a query for `proxy`."""
    tokens: list[str] = []
    for tok in _TOKEN.findall(text.lower()):
        if tok in STOPWORDS:
            continue
        tokens.append(tok)
        parts = re.split(r"[._-]", tok)
        if len(parts) > 1:
            tokens.extend(p for p in parts if p and p not in STOPWORDS)
    return tokens


class BM25Index:
    def __init__(self, k1: float = 1.2, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.ids: list[str] = []
        self.postings: dict[str, list[tuple[int, int]]] = {}
        self.idf: dict[str, float] = {}
        self.doc_len = np.zeros(0)

    def fit(self, ids: list[str], texts: list[str]) -> BM25Index:
        self.ids = list(ids)
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        lengths = []
        for i, text in enumerate(texts):
            counts = Counter(tokenize(text))
            lengths.append(sum(counts.values()))
            for term, tf in counts.items():
                postings[term].append((i, tf))
        self.postings = dict(postings)
        self.doc_len = np.asarray(lengths, dtype=np.float64)
        n = len(texts)
        self.idf = {
            t: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.postings.items()
        }
        return self

    def scores(self, query: str) -> np.ndarray:
        scores = np.zeros(len(self.ids))
        if not self.ids:
            return scores
        avg_len = self.doc_len.mean() or 1.0
        norm = self.k1 * (1 - self.b + self.b * self.doc_len / avg_len)
        for term in set(tokenize(query)):
            plist = self.postings.get(term)
            if not plist:
                continue
            idx = np.fromiter((d for d, _ in plist), dtype=np.int64, count=len(plist))
            tf = np.fromiter((f for _, f in plist), dtype=np.float64, count=len(plist))
            scores[idx] += self.idf[term] * tf * (self.k1 + 1) / (tf + norm[idx])
        return scores

    def search(self, query: str, k: int = 10) -> list[Hit]:
        scores = self.scores(query)
        if not len(scores):
            return []
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [Hit(self.ids[i], float(scores[i])) for i in top if scores[i] > 0]
