import pytest

from docpilot.eval.metrics import dedupe, hit_at_k, ndcg_at_k, recall_at_k, reciprocal_rank
from docpilot.eval.runner import evaluate, load_questions, to_markdown, update_readme
from docpilot.pipeline import build_retrievers
from tests.conftest import FIXTURES


def test_metrics_on_a_hand_computed_example():
    ranked = ["x", "a", "y", "b"]
    relevant = {"a", "b"}
    assert reciprocal_rank(ranked, relevant) == 0.5
    assert hit_at_k(ranked, relevant, 1) == 0.0
    assert recall_at_k(ranked, relevant, 2) == 0.5
    assert recall_at_k(ranked, relevant, 4) == 1.0
    # DCG = 1/log2(3) + 1/log2(5); IDCG = 1 + 1/log2(3)
    assert ndcg_at_k(ranked, relevant, 4) == pytest.approx((0.6309 + 0.4307) / 1.6309, abs=1e-3)


def test_perfect_ranking_scores_one():
    assert ndcg_at_k(["a", "b"], {"a", "b"}, 10) == pytest.approx(1.0)
    assert reciprocal_rank(["a"], {"a"}) == 1.0


def test_dedupe_keeps_first_occurrence():
    assert dedupe(["p1", "p1", "p2", "p1", "p3"]) == ["p1", "p2", "p3"]


def test_evaluate_on_fixture_questions(chunks):
    questions = load_questions(FIXTURES / "questions.jsonl")
    retriever = build_retrievers(chunks, ["bm25"])["bm25"]
    report = evaluate("bm25", retriever, questions, {c.chunk_id: c.doc_id for c in chunks})
    assert report.n == 3
    assert report.mrr == pytest.approx(1.0)
    assert report.misses == []
    assert "| bm25 | 1.000 |" in to_markdown([report])


def test_update_readme_replaces_only_the_marked_block(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text("intro\n<!-- results:start -->\nold\n<!-- results:end -->\nfooter\n")
    assert update_readme(readme, "NEW TABLE")
    assert (
        readme.read_text()
        == "intro\n<!-- results:start -->\nNEW TABLE\n<!-- results:end -->\nfooter\n"
    )


def test_update_readme_without_markers_does_nothing(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text("no markers")
    assert not update_readme(readme, "x")
    assert readme.read_text() == "no markers"
