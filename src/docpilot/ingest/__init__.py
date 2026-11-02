"""Fetch, clean and chunk documentation."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from docpilot.ingest.chunker import Chunk, chunk_page
from docpilot.ingest.markdown import iter_pages

K8S_REPO = "https://github.com/kubernetes/website"
K8S_DOCS_SUBDIR = "content/en/docs"


def fetch_kubernetes_docs(dest: Path, ref: str | None = None) -> Path:
    """Sparse-clone only the English docs of kubernetes/website (about 25 MB)."""
    dest = Path(dest)
    if not (dest / ".git").exists():
        subprocess.run(
            ["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", K8S_REPO, str(dest)],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(dest), "sparse-checkout", "set", K8S_DOCS_SUBDIR], check=True
        )
    if ref:
        subprocess.run(["git", "-C", str(dest), "fetch", "--depth", "1", "origin", ref], check=True)
        subprocess.run(["git", "-C", str(dest), "checkout", "FETCH_HEAD"], check=True)
    return dest / K8S_DOCS_SUBDIR


def build_chunks(docs_root: Path, max_words: int = 220, overlap: int = 40) -> list[Chunk]:
    chunks: list[Chunk] = []
    for page in iter_pages(Path(docs_root)):
        chunks.extend(chunk_page(page, max_words=max_words, overlap=overlap))
    return chunks


def save_chunks(chunks: list[Chunk], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")


def load_chunks(path: Path) -> list[Chunk]:
    with Path(path).open(encoding="utf-8") as f:
        return [Chunk(**json.loads(line)) for line in f if line.strip()]
