"""Vector store on PostgreSQL with the pgvector extension (HNSW index, cosine distance)."""

from __future__ import annotations

import numpy as np

from docpilot.retrieval.base import Hit


class PgVectorStore:
    def __init__(self, database_url: str, dim: int, table: str = "docpilot_chunks"):
        import psycopg  # optional dependency
        from pgvector.psycopg import register_vector

        if not table.isidentifier():
            raise ValueError(f"invalid table name: {table!r}")
        self.table = table
        self.dim = dim
        self.conn = psycopg.connect(database_url, autocommit=True)
        self.conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(self.conn)
        self.conn.execute(
            f"CREATE TABLE IF NOT EXISTS {table} ("
            " chunk_id text PRIMARY KEY,"
            f" embedding vector({dim}) NOT NULL)"
        )
        self.conn.execute(
            f"CREATE INDEX IF NOT EXISTS {table}_hnsw ON {table}"
            " USING hnsw (embedding vector_cosine_ops)"
        )

    def add(self, ids: list[str], vectors: np.ndarray, batch_size: int = 1000) -> None:
        vectors = np.asarray(vectors, dtype=np.float32)
        with self.conn.cursor() as cur:
            for start in range(0, len(ids), batch_size):
                rows = list(
                    zip(ids[start : start + batch_size], vectors[start : start + batch_size])
                )
                cur.executemany(
                    f"INSERT INTO {self.table} (chunk_id, embedding) VALUES (%s, %s)"
                    " ON CONFLICT (chunk_id) DO UPDATE SET embedding = EXCLUDED.embedding",
                    rows,
                )

    def count(self) -> int:
        return self.conn.execute(f"SELECT count(*) FROM {self.table}").fetchone()[0]

    def clear(self) -> None:
        self.conn.execute(f"TRUNCATE {self.table}")

    def search(self, vector: np.ndarray, k: int = 10) -> list[Hit]:
        rows = self.conn.execute(
            f"SELECT chunk_id, 1 - (embedding <=> %s) AS score FROM {self.table}"
            " ORDER BY embedding <=> %s LIMIT %s",
            (np.asarray(vector, dtype=np.float32), np.asarray(vector, dtype=np.float32), k),
        ).fetchall()
        return [Hit(chunk_id, float(score)) for chunk_id, score in rows]
