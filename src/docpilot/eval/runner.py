"""Run every retriever against the question set and report one row per retriever."""

from __future__ import annotations

import json
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path

from docpilot.eval.metrics import dedupe, hit_at_k, ndcg_at_k, recall_at_k, reciprocal_rank
from docpilot.retrieval.base import Retriever

README_START = "<!-- results:start -->"
README_END = "<!-- results:end -->"


@dataclass
class Question:
    id: str
    question: str
    relevant: list[str]
    category: str = ""


@dataclass
class Report:
    name: str
    n: int
    mrr: float
    hit_at_1: float
    recall_at_5: float
    recall_at_10: float
    ndcg_at_10: float
    latency_p50_ms: float
    misses: list[str] = field(default_factory=list)


def load_questions(path: Path) -> list[Question]:
    with Path(path).open(encoding="utf-8") as f:
        return [Question(**json.loads(line)) for line in f if line.strip()]


def evaluate(
    name: str,
    retriever: Retriever,
    questions: list[Question],
    chunk_to_doc: dict[str, str],
    depth: int = 50,
) -> Report:
    rows = []
    latencies = []
    misses = []
    for q in questions:
        start = time.perf_counter()
        hits = retriever.search(q.question, depth)
        latencies.append((time.perf_counter() - start) * 1000)
        ranked = dedupe([chunk_to_doc[h.chunk_id] for h in hits])
        relevant = set(q.relevant)
        rows.append(
            (
                reciprocal_rank(ranked, relevant),
                hit_at_k(ranked, relevant, 1),
                recall_at_k(ranked, relevant, 5),
                recall_at_k(ranked, relevant, 10),
                ndcg_at_k(ranked, relevant, 10),
            )
        )
        if not hit_at_k(ranked, relevant, 10):
            misses.append(q.id)
    n = len(rows)
    mean = [sum(col) / n for col in zip(*rows)] if n else [0.0] * 5
    return Report(
        name,
        n,
        *mean,
        latency_p50_ms=statistics.median(latencies) if latencies else 0.0,
        misses=misses,
    )


def to_markdown(reports: list[Report], subtitle: str = "") -> str:
    lines = []
    if subtitle:
        lines += [subtitle, ""]
    lines += [
        "| Retriever | MRR | Hit@1 | Recall@5 | Recall@10 | nDCG@10 | p50 latency |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in reports:
        lines.append(
            f"| {r.name} | {r.mrr:.3f} | {r.hit_at_1:.3f} | {r.recall_at_5:.3f} | "
            f"{r.recall_at_10:.3f} | {r.ndcg_at_10:.3f} | {r.latency_p50_ms:.0f} ms |"
        )
    return "\n".join(lines)


def update_readme(readme: Path, table: str) -> bool:
    text = Path(readme).read_text(encoding="utf-8")
    if README_START not in text or README_END not in text:
        return False
    head, rest = text.split(README_START, 1)
    _, tail = rest.split(README_END, 1)
    Path(readme).write_text(f"{head}{README_START}\n{table}\n{README_END}{tail}", encoding="utf-8")
    return True
