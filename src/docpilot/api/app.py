"""Search API. Phase 1 exposes retrieval only; answer generation comes in phase 2.

Configuration by environment variable:
  DOCPILOT_CHUNKS        chunk file (default data/chunks.jsonl)
  DOCPILOT_RETRIEVERS    comma list from bm25,dense,hybrid (default bm25,dense,hybrid)
  DOCPILOT_MODEL         sentence-transformers model for dense retrieval
  DOCPILOT_DATABASE_URL  if set, dense vectors live in PostgreSQL + pgvector
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from docpilot.ingest import load_chunks
from docpilot.pipeline import build_retrievers
from docpilot.retrieval.dense import DEFAULT_MODEL


class Result(BaseModel):
    chunk_id: str
    score: float
    title: str
    section: str
    url: str
    text: str


class SearchResponse(BaseModel):
    query: str
    method: str
    results: list[Result]


state: dict = {}


def load_state(chunks_path: str, names: list[str], **kwargs) -> None:
    chunks = load_chunks(Path(chunks_path))
    state["chunks"] = {c.chunk_id: c for c in chunks}
    state["retrievers"] = build_retrievers(chunks, names, **kwargs)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if "retrievers" not in state:  # tests inject their own state
        names = os.environ.get("DOCPILOT_RETRIEVERS", "bm25,dense,hybrid").split(",")
        load_state(
            os.environ.get("DOCPILOT_CHUNKS", "data/chunks.jsonl"),
            [n.strip() for n in names if n.strip()],
            model=os.environ.get("DOCPILOT_MODEL", DEFAULT_MODEL),
            database_url=os.environ.get("DOCPILOT_DATABASE_URL") or None,
        )
    yield


app = FastAPI(title="docpilot", version="0.1.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "chunks": len(state.get("chunks", {})),
        "retrievers": sorted(state.get("retrievers", {})),
    }


@app.get("/search", response_model=SearchResponse)
def search(
    q: str = Query(..., min_length=2, max_length=500),
    k: int = Query(5, ge=1, le=50),
    method: str = Query("hybrid"),
) -> SearchResponse:
    retriever = state["retrievers"].get(method)
    if retriever is None:
        raise HTTPException(400, f"method must be one of {sorted(state['retrievers'])}")
    results = []
    for hit in retriever.search(q, k):
        c = state["chunks"][hit.chunk_id]
        results.append(
            Result(
                chunk_id=c.chunk_id,
                score=hit.score,
                title=c.title,
                section=c.section,
                url=c.url,
                text=c.text,
            )
        )
    return SearchResponse(query=q, method=method, results=results)
