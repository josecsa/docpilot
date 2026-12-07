"""Command line: docpilot fetch | ingest | eval | serve, for any Markdown corpus."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path

from docpilot.retrieval.dense import DEFAULT_MODEL


def _corpus(args):
    from docpilot.ingest import Corpus

    return Corpus.load(Path(args.corpus))


def cmd_fetch(args) -> None:
    from docpilot.ingest import fetch_corpus

    corpus = _corpus(args)
    docs = fetch_corpus(corpus, Path(args.dest or f"data/{corpus.name}"))
    print(f"{corpus.name} docs at {docs}")


def cmd_ingest(args) -> None:
    from docpilot.ingest import build_chunks, save_chunks

    if args.docs:
        docs, base_url = Path(args.docs), args.base_url
    else:
        corpus = _corpus(args)
        docs, base_url = Path(f"data/{corpus.name}") / corpus.docs_dir, corpus.base_url
    chunks = build_chunks(docs, base_url, max_words=args.max_words, overlap=args.overlap)
    save_chunks(chunks, Path(args.out))
    pages = len({c.doc_id for c in chunks})
    print(f"{len(chunks)} chunks from {pages} pages -> {args.out}")


def cmd_eval(args) -> None:
    from docpilot.eval.runner import evaluate, load_questions, to_markdown, update_readme
    from docpilot.ingest import load_chunks
    from docpilot.pipeline import build_retrievers

    chunks = load_chunks(Path(args.chunks))
    questions = load_questions(Path(args.questions))
    names = [n.strip() for n in args.retrievers.split(",") if n.strip()]
    retrievers = build_retrievers(chunks, names, model=args.model, cache_dir=Path(args.cache_dir))
    chunk_to_doc = {c.chunk_id: c.doc_id for c in chunks}

    reports = [evaluate(name, retrievers[name], questions, chunk_to_doc) for name in names]
    subtitle = (
        f"{len(questions)} questions, {len(chunks)} chunks from "
        f"{len({c.doc_id for c in chunks})} pages."
    )
    if {"dense", "hybrid"} & set(names):
        subtitle += f" Dense model: `{args.model}`."
    table = to_markdown(reports, subtitle)
    print(table)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "retrieval.md").write_text(table + "\n", encoding="utf-8")
    (out / "retrieval.json").write_text(
        json.dumps([asdict(r) for r in reports], indent=2) + "\n", encoding="utf-8"
    )
    if args.update_readme and update_readme(Path(args.update_readme), table):
        print(f"updated {args.update_readme}")

    failing = [r.name for r in reports if r.mrr < args.min_mrr]
    if failing:
        raise SystemExit(f"MRR below {args.min_mrr} for: {', '.join(failing)}")


def cmd_serve(args) -> None:
    import uvicorn

    os.environ.setdefault("DOCPILOT_CHUNKS", args.chunks)
    uvicorn.run("docpilot.api.app:app", host=args.host, port=args.port)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="docpilot")
    sub = parser.add_subparsers(dest="command", required=True)

    corpus_help = "corpus config (corpora/*.yaml)"
    p = sub.add_parser("fetch", help="download a corpus's docs (sparse git clone)")
    p.add_argument("--corpus", default="corpora/kubernetes.yaml", help=corpus_help)
    p.add_argument("--dest", default=None, help="default: data/<corpus name>")
    p.set_defaults(func=cmd_fetch)

    p = sub.add_parser("ingest", help="clean and chunk the docs")
    p.add_argument("--corpus", default="corpora/kubernetes.yaml", help=corpus_help)
    p.add_argument("--docs", default=None, help="any local Markdown folder (overrides --corpus)")
    p.add_argument("--base-url", default="", help="public URL of --docs, for citations")
    p.add_argument("--out", default="data/chunks.jsonl")
    p.add_argument("--max-words", type=int, default=220)
    p.add_argument("--overlap", type=int, default=40)
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("eval", help="score retrievers on the question set")
    p.add_argument("--chunks", default="data/chunks.jsonl")
    p.add_argument("--questions", default="eval/questions.jsonl")
    p.add_argument("--retrievers", default="bm25,dense,hybrid")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--cache-dir", default="data/cache")
    p.add_argument("--out", default="results")
    p.add_argument("--update-readme", default=None, metavar="README.md")
    p.add_argument("--min-mrr", type=float, default=0.0, help="exit 1 if any retriever scores less")
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("serve", help="run the search API")
    p.add_argument("--chunks", default="data/chunks.jsonl")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(func=cmd_serve)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
