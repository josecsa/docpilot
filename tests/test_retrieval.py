import numpy as np
import pytest

from docpilot.pipeline import build_retrievers
from docpilot.retrieval import BM25Index, Hit, InMemoryVectorStore, reciprocal_rank_fusion
from docpilot.retrieval.bm25 import tokenize


def test_tokenize_keeps_identifiers_and_their_parts():
    tokens = tokenize("The kube-proxy reads spec.replicas")
    assert "kube-proxy" in tokens and "proxy" in tokens
    assert "spec.replicas" in tokens and "replicas" in tokens
    assert "the" not in tokens


def test_bm25_ranks_the_matching_document_first():
    index = BM25Index().fit(
        ["a", "b", "c"],
        ["pods run containers", "services expose pods on a port", "etcd snapshot backup"],
    )
    hits = index.search("etcd backup", k=3)
    assert hits[0].chunk_id == "c"
    assert all(h.score > 0 for h in hits)


def test_bm25_returns_nothing_for_unknown_terms():
    index = BM25Index().fit(["a"], ["pods run containers"])
    assert index.search("zebra") == []


def test_bm25_prefers_rarer_terms():
    index = BM25Index().fit(["a", "b"], ["pod pod pod node", "pod daemonset"])
    assert index.search("daemonset pod")[0].chunk_id == "b"


def test_rrf_combines_rankings():
    a = [Hit("x", 9.0), Hit("y", 5.0)]
    b = [Hit("y", 0.9), Hit("z", 0.8)]
    fused = reciprocal_rank_fusion([a, b], k=60)
    assert fused[0].chunk_id == "y"  # present in both lists
    assert fused[0].score == pytest.approx(1 / 62 + 1 / 61)
    assert {h.chunk_id for h in fused} == {"x", "y", "z"}


def test_in_memory_store_uses_cosine_similarity():
    store = InMemoryVectorStore()
    store.add(["a", "b"], np.array([[1.0, 0.0], [0.0, 3.0]]))
    hits = store.search(np.array([0.0, 1.0]), k=2)
    assert [h.chunk_id for h in hits] == ["b", "a"]
    assert hits[0].score == pytest.approx(1.0)


@pytest.mark.parametrize("name", ["bm25", "dense", "hybrid"])
def test_every_retriever_finds_the_etcd_page(chunks, embedder, tmp_path, name):
    retriever = build_retrievers(chunks, [name], embedder=embedder, cache_dir=tmp_path)[name]
    by_id = {c.chunk_id: c for c in chunks}
    hits = retriever.search("etcd snapshot", k=3)
    assert by_id[hits[0].chunk_id].doc_id == "tasks/backup-etcd"


def test_embeddings_are_cached(chunks, embedder, tmp_path):
    build_retrievers(chunks, ["dense"], embedder=embedder, cache_dir=tmp_path)
    assert len(list(tmp_path.glob("emb-*.npy"))) == 1
    build_retrievers(chunks, ["dense"], embedder=embedder, cache_dir=tmp_path)
    assert len(list(tmp_path.glob("emb-*.npy"))) == 1


def test_unknown_retriever_is_rejected(chunks):
    with pytest.raises(ValueError):
        build_retrievers(chunks, ["magic"])
