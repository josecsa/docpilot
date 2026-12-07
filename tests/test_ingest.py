from pathlib import Path

from docpilot.ingest import load_chunks, save_chunks
from docpilot.ingest.chunker import split_sections, window
from docpilot.ingest.markdown import (
    clean_markdown,
    doc_id_from_path,
    iter_pages,
    split_front_matter,
)


def test_front_matter_is_parsed_and_removed():
    meta, body = split_front_matter("---\ntitle: Pods\nweight: 10\n---\n\nHello")
    assert meta == {"title": "Pods", "weight": 10}
    assert body.strip() == "Hello"


def test_clean_markdown_handles_hugo_shortcodes_and_links():
    raw = (
        'A {{< glossary_tooltip text="containers" term_id="container" >}} runs.\n'
        "{{< note >}}\nKeep this.\n{{< /note >}}\n"
        '{{% heading "prerequisites" %}}\n'
        'See [the docs]({{< ref "/docs/x" >}}) and ![img](a.png).\n<!-- hidden -->'
    )
    text = clean_markdown(raw)
    assert "A containers runs." in text
    assert "Keep this." in text and "{{" not in text
    assert "Before you begin" in text
    assert "See the docs and ." in text
    assert "hidden" not in text


def test_doc_id_drops_index_files():
    root = Path("/docs")
    assert (
        doc_id_from_path(root / "concepts/workloads/pods/_index.md", root)
        == "concepts/workloads/pods"
    )
    assert doc_id_from_path(root / "tasks/backup-etcd.md", root) == "tasks/backup-etcd"


def test_draft_pages_are_skipped(docs_root):
    ids = {p.doc_id for p in iter_pages(docs_root)}
    assert "tasks/draft" not in ids
    assert ids == {
        "concepts/workloads/pods",
        "concepts/services-networking/service",
        "tasks/backup-etcd",
    }


def test_hash_lines_inside_code_fences_are_not_headings():
    text = "Intro text here\n## Real\nbody\n```yaml\n# comment\nkey: v\n```\n"
    sections = split_sections(text)
    assert [s for s, _ in sections] == ["", "Real"]
    assert "# comment" in sections[1][1]


def test_heading_path_is_nested():
    text = "# A\nx\n## B\ny\n### C\nz\n## D\nw"
    assert [s for s, _ in split_sections(text)] == ["A", "A > B", "A > B > C", "A > D"]


def test_window_overlaps_and_covers_everything():
    words = [str(i) for i in range(25)]
    pieces = window(words, size=10, overlap=3)
    assert pieces[0] == words[:10]
    assert pieces[1][0] == "7"
    assert pieces[-1][-1] == "24"


def test_chunks_carry_title_section_and_url(chunks):
    init = [c for c in chunks if c.section == "Init containers"][0]
    assert init.doc_id == "concepts/workloads/pods"
    assert init.url == "https://kubernetes.io/docs/concepts/workloads/pods/"
    assert init.indexed_text.startswith("Pods > Init containers\n")
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_chunks_round_trip_through_jsonl(chunks, tmp_path):
    path = tmp_path / "chunks.jsonl"
    save_chunks(chunks, path)
    assert load_chunks(path) == chunks


def test_any_markdown_folder_without_base_url(tmp_path):
    (tmp_path / "guide").mkdir()
    (tmp_path / "guide" / "setup.md").write_text("# Setup\n\nInstall it with pip.\n")
    pages = list(iter_pages(tmp_path))
    assert [p.doc_id for p in pages] == ["guide/setup"]
    assert pages[0].url == "guide/setup.md"


def test_corpus_configs_load():
    from pathlib import Path

    from docpilot.ingest import Corpus

    root = Path(__file__).resolve().parents[1] / "corpora"
    names = {Corpus.load(p).name for p in root.glob("*.yaml")}
    assert {"kubernetes", "fastapi"} <= names
    k8s = Corpus.load(root / "kubernetes.yaml")
    assert k8s.ref and k8s.questions == "eval/questions.jsonl"
