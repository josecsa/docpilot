import pytest
from fastapi.testclient import TestClient

from docpilot.api import app as api
from docpilot.ingest import save_chunks


@pytest.fixture
def client(chunks, embedder, tmp_path):
    path = tmp_path / "chunks.jsonl"
    save_chunks(chunks, path)
    api.load_state(str(path), ["bm25", "dense", "hybrid"], embedder=embedder, cache_dir=tmp_path)
    with TestClient(api.app) as c:
        yield c
    api.state.clear()


def test_health_reports_loaded_index(client, chunks):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["chunks"] == len(chunks)
    assert body["retrievers"] == ["bm25", "dense", "hybrid"]


@pytest.mark.parametrize("method", ["bm25", "dense", "hybrid"])
def test_search_returns_sources_with_urls(client, method):
    body = client.get("/search", params={"q": "etcd snapshot", "k": 2, "method": method}).json()
    assert body["method"] == method
    top = body["results"][0]
    assert top["url"] == "https://kubernetes.io/docs/tasks/backup-etcd/"
    assert top["title"] == "Back up an etcd cluster"


def test_search_validates_input(client):
    assert client.get("/search", params={"q": "x"}).status_code == 422
    assert client.get("/search", params={"q": "pods", "k": 500}).status_code == 422
    assert client.get("/search", params={"q": "pods", "method": "magic"}).status_code == 400
