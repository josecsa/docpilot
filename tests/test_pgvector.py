"""Runs only when DOCPILOT_DATABASE_URL points at PostgreSQL with pgvector (CI starts one)."""

import os
import uuid

import numpy as np
import pytest

DATABASE_URL = os.environ.get("DOCPILOT_DATABASE_URL")
pytestmark = [
    pytest.mark.postgres,
    pytest.mark.skipif(not DATABASE_URL, reason="DOCPILOT_DATABASE_URL not set"),
]


@pytest.fixture
def store():
    from docpilot.retrieval.pgvector_store import PgVectorStore

    table = f"test_{uuid.uuid4().hex[:8]}"
    s = PgVectorStore(DATABASE_URL, dim=3, table=table)
    yield s
    s.conn.execute(f"DROP TABLE {table}")
    s.conn.close()


def test_insert_search_and_upsert(store):
    store.add(["a", "b", "c"], np.array([[1, 0, 0], [0, 1, 0], [0.9, 0.1, 0]], dtype=np.float32))
    assert store.count() == 3
    hits = store.search(np.array([1, 0, 0], dtype=np.float32), k=2)
    assert [h.chunk_id for h in hits] == ["a", "c"]
    assert hits[0].score == pytest.approx(1.0, abs=1e-5)

    store.add(["a"], np.array([[0, 0, 1]], dtype=np.float32))
    assert store.count() == 3
    assert store.search(np.array([0, 0, 1], dtype=np.float32), k=1)[0].chunk_id == "a"


def test_matches_in_memory_store(store):
    from docpilot.retrieval import InMemoryVectorStore

    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(50, 3)).astype(np.float32)
    ids = [f"c{i}" for i in range(50)]
    store.add(ids, vectors)
    memory = InMemoryVectorStore()
    memory.add(ids, vectors)
    query = rng.normal(size=3).astype(np.float32)
    assert [h.chunk_id for h in store.search(query, 5)] == [
        h.chunk_id for h in memory.search(query, 5)
    ]


def test_rejects_unsafe_table_names():
    from docpilot.retrieval.pgvector_store import PgVectorStore

    with pytest.raises(ValueError):
        PgVectorStore(DATABASE_URL, dim=3, table="x; DROP TABLE y")
