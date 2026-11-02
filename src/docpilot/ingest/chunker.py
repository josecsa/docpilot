"""Split pages into retrievable chunks.

Strategy: split on Markdown headings first (never inside code fences), then cut long
sections into overlapping word windows. Each chunk carries its heading path, which is
prepended to the text that gets indexed ("Pods > Using Pods > Static Pods: ...").
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from docpilot.ingest.markdown import Page

_HEADING = re.compile(r"^(#{1,4})\s+(.*?)\s*#*\s*$")
_FENCE = re.compile(r"^\s*(```|~~~)")


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    section: str
    url: str
    text: str

    @property
    def indexed_text(self) -> str:
        header = self.title if not self.section else f"{self.title} > {self.section}"
        return f"{header}\n{self.text}"

    def to_dict(self) -> dict:
        return asdict(self)


def split_sections(text: str) -> list[tuple[str, str]]:
    """Return (heading path, body) pairs. Lines starting with '#' inside code fences are code."""
    sections: list[tuple[str, list[str]]] = [("", [])]
    stack: list[tuple[int, str]] = []
    in_fence = False
    for line in text.splitlines():
        if _FENCE.match(line):
            in_fence = not in_fence
        match = None if in_fence else _HEADING.match(line)
        if match:
            level, name = len(match.group(1)), match.group(2).strip()
            stack = [(lvl, n) for lvl, n in stack if lvl < level] + [(level, name)]
            sections.append((" > ".join(n for _, n in stack), []))
        else:
            sections[-1][1].append(line)
    return [
        (path, "\n".join(lines).strip()) for path, lines in sections if "\n".join(lines).strip()
    ]


def window(words: list[str], size: int, overlap: int) -> list[list[str]]:
    if size <= overlap:
        raise ValueError("chunk size must be larger than the overlap")
    if len(words) <= size:
        return [words]
    step = size - overlap
    out = []
    for start in range(0, len(words), step):
        out.append(words[start : start + size])
        if start + size >= len(words):
            break
    return out


def chunk_page(
    page: Page, max_words: int = 220, overlap: int = 40, min_words: int = 8
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for section, body in split_sections(page.text):
        words = body.split()
        if len(words) < min_words:
            continue
        for piece in window(words, max_words, overlap):
            chunks.append(
                Chunk(
                    chunk_id=f"{page.doc_id}#{len(chunks)}",
                    doc_id=page.doc_id,
                    title=page.title,
                    section=section,
                    url=page.url,
                    text=" ".join(piece),
                )
            )
    return chunks
