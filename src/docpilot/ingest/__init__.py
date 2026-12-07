"""Fetch, clean and chunk any Markdown documentation set."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import yaml

from docpilot.ingest.chunker import Chunk, chunk_page
from docpilot.ingest.markdown import iter_pages


@dataclass
class Corpus:
    """A documentation set: a git repository, the folder that holds its Markdown, and the
    public URL the pages are served from. See corpora/*.yaml."""

    name: str
    repo: str
    docs_dir: str
    base_url: str
    ref: str | None = None
    questions: str | None = None

    @classmethod
    def load(cls, path: Path) -> Corpus:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls(**data)


def fetch_corpus(corpus: Corpus, dest: Path) -> Path:
    """Sparse-clone only the docs folder of the corpus repository, pinned to `ref` if set."""
    dest = Path(dest)
    if not (dest / ".git").exists():
        subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "--filter=blob:none",
                "--sparse",
                corpus.repo,
                str(dest),
            ],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(dest), "sparse-checkout", "set", corpus.docs_dir], check=True
        )
    if corpus.ref:
        subprocess.run(
            ["git", "-C", str(dest), "fetch", "--depth", "1", "origin", corpus.ref], check=True
        )
        subprocess.run(["git", "-C", str(dest), "checkout", "FETCH_HEAD"], check=True)
    return dest / corpus.docs_dir


def build_chunks(
    docs_root: Path, base_url: str = "", max_words: int = 220, overlap: int = 40
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for page in iter_pages(Path(docs_root), base_url):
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
