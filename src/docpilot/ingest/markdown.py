"""Parse Markdown pages into plain text.

Plain Markdown works as is. Hugo shortcodes (Kubernetes, many project sites) are cleaned too.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

_FRONT_MATTER = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)
_HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
# {{< glossary_tooltip text="containers" term_id="container" >}} -> containers
_TOOLTIP = re.compile(r"\{\{[<%]\s*glossary_tooltip[^}]*?text=\"([^\"]*)\"[^}]*?[>%]\}\}")
# {{% heading "prerequisites" %}} -> Prerequisites
_HEADING_SC = re.compile(r"\{\{[<%]\s*heading\s+\"([^\"]+)\"\s*[>%]\}\}")
# Any other shortcode, opening or closing: drop the tag, keep what is between tags.
_SHORTCODE = re.compile(r"\{\{[<%].*?[>%]\}\}", re.DOTALL)
# [text](target) -> text  (images are dropped entirely)
_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_HTML_TAG = re.compile(r"</?[a-zA-Z][^>]*>")
_BLANK_LINES = re.compile(r"\n{3,}")

_HEADING_NAMES = {
    "prerequisites": "Before you begin",
    "whatsnext": "What's next",
    "objectives": "Objectives",
    "cleanup": "Cleaning up",
    "synopsis": "Synopsis",
    "options": "Options",
    "seealso": "See also",
}


@dataclass
class Page:
    doc_id: str
    title: str
    text: str
    url: str
    meta: dict = field(default_factory=dict)


def split_front_matter(raw: str) -> tuple[dict, str]:
    match = _FRONT_MATTER.match(raw)
    if not match:
        return {}, raw
    try:
        meta = yaml.safe_load(match.group(1)) or {}
    except yaml.YAMLError:
        meta = {}
    if not isinstance(meta, dict):
        meta = {}
    return meta, raw[match.end() :]


def clean_markdown(body: str) -> str:
    text = _HTML_COMMENT.sub("", body)
    text = _TOOLTIP.sub(r"\1", text)
    text = _HEADING_SC.sub(lambda m: _HEADING_NAMES.get(m.group(1), m.group(1).title()), text)
    text = _SHORTCODE.sub("", text)
    text = _IMAGE.sub("", text)
    text = _LINK.sub(r"\1", text)
    text = _HTML_TAG.sub("", text)
    text = "\n".join(line.rstrip() for line in text.splitlines())
    return _BLANK_LINES.sub("\n\n", text).strip()


def doc_id_from_path(path: Path, root: Path) -> str:
    """`concepts/workloads/pods/_index.md` -> `concepts/workloads/pods`."""
    rel = path.relative_to(root).with_suffix("")
    parts = list(rel.parts)
    if parts and parts[-1] in ("_index", "index"):
        parts = parts[:-1]
    return "/".join(parts) or "index"


def load_page(path: Path, root: Path, base_url: str = "") -> Page:
    meta, body = split_front_matter(path.read_text(encoding="utf-8", errors="replace"))
    doc_id = doc_id_from_path(path, root)
    title = str(meta.get("title") or doc_id.rsplit("/", 1)[-1].replace("-", " "))
    if not base_url:
        url = path.relative_to(root).as_posix()
    elif doc_id == "index":
        url = f"{base_url.rstrip('/')}/"
    else:
        url = f"{base_url.rstrip('/')}/{doc_id}/"
    return Page(doc_id=doc_id, title=title, text=clean_markdown(body), url=url, meta=meta)


def iter_pages(root: Path, base_url: str = ""):
    for path in sorted([*root.rglob("*.md"), *root.rglob("*.mdx")]):
        page = load_page(path, root, base_url)
        if page.meta.get("draft") or not page.text:
            continue
        yield page
