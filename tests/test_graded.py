import json
import math
from pathlib import Path

import pytest

from ragbench.bench import evaluate
from ragbench.chunking import whole_document
from ragbench.data import Dataset, DatasetError, Document, Query, load_beir, load_dataset
from ragbench.metrics import Ranking, ndcg_at_k
from ragbench.report import dataset_fingerprint
from ragbench.retrievers import BM25


def d(rank: int) -> float:
    return 1 / math.log2(rank + 1)


GRADES = {"a": 3, "b": 1}
RELEVANT = frozenset(GRADES)


def test_graded_ndcg_uses_the_grade_as_gain() -> None:
    # Linear gain, as trec_eval and BEIR's evaluation compute nDCG.
    ideal = 3 * d(1) + 1 * d(2)
    assert ndcg_at_k(["a", "b", "x"], RELEVANT, 3, GRADES) == pytest.approx(1.0)
    assert ndcg_at_k(["b", "a", "x"], RELEVANT, 3, GRADES) == pytest.approx(
        (1 * d(1) + 3 * d(2)) / ideal
    )
    assert ndcg_at_k(["x", "b"], RELEVANT, 2, GRADES) == pytest.approx(1 * d(2) / ideal)


def test_graded_ndcg_of_a_tie_is_the_mean_of_both_orders() -> None:
    tied = Ranking((("a", "b"), ("x",)))
    both_orders = (
        ndcg_at_k(["a", "b", "x"], RELEVANT, 3, GRADES)
        + ndcg_at_k(["b", "a", "x"], RELEVANT, 3, GRADES)
    ) / 2
    assert ndcg_at_k(tied, RELEVANT, 3, GRADES) == pytest.approx(both_orders)


def test_unit_grades_score_exactly_like_binary_labels() -> None:
    ranked = ["x", "b", "y", "a"]
    unit = {"a": 1, "b": 1}
    for k in (1, 2, 4):
        assert ndcg_at_k(ranked, RELEVANT, k, unit) == ndcg_at_k(ranked, RELEVANT, k)


def write_beir(root: Path, qrels: str) -> Path:
    (root / "qrels").mkdir(parents=True)
    corpus = [
        {"_id": "d1", "title": "Refunds", "text": "Annual plans are refunded within 14 days."},
        {"_id": "d2", "title": "Billing", "text": "Refunds of monthly plans go to the card."},
    ]
    (root / "corpus.jsonl").write_text("\n".join(json.dumps(r) for r in corpus))
    (root / "queries.jsonl").write_text(json.dumps({"_id": "q1", "text": "refunds"}))
    (root / "qrels" / "test.tsv").write_text(qrels)
    return root


def test_beir_keeps_relevance_grades(tmp_path: Path) -> None:
    dataset = load_beir(write_beir(tmp_path / "graded", "q1\td1\t2\nq1\td2\t1\n"))

    (query,) = dataset.queries
    assert query.relevant == frozenset({"d1", "d2"})
    assert query.gains() == {"d1": 2, "d2": 1}


def test_binary_beir_qrels_store_no_grades(tmp_path: Path) -> None:
    dataset = load_beir(write_beir(tmp_path / "binary", "q1\td1\t1\nq1\td2\t0\n"))

    (query,) = dataset.queries
    assert query.grades == ()
    assert query.gains() == {"d1": 1}


def test_evaluation_scores_with_the_grades() -> None:
    documents = (
        Document("d1", "Refunds", "Annual plans are refunded within 14 days."),
        Document("d2", "Billing", "Refunds refunds: monthly refunds go to the card."),
    )
    relevant = frozenset({"d1", "d2"})
    binary = Dataset("t", documents, (Query("q", "refunds", relevant),))
    graded = Dataset("t", documents, (Query("q", "refunds", relevant, (("d1", 2), ("d2", 1))),))

    # BM25 puts d2 first; both documents are relevant, but d1 is the better answer.
    assert evaluate(binary, whole_document(), BM25(), 2).ndcg == pytest.approx(1.0)
    assert evaluate(graded, whole_document(), BM25(), 2).ndcg == pytest.approx(
        (1 * d(1) + 2 * d(2)) / (2 * d(1) + 1 * d(2))
    )


def write_native(root: Path, relevant: object) -> Path:
    root.mkdir(parents=True)
    docs = [{"id": "a", "text": "alpha"}, {"id": "b", "text": "beta"}]
    (root / "documents.jsonl").write_text("\n".join(json.dumps(r) for r in docs))
    (root / "queries.jsonl").write_text(json.dumps({"id": "q", "text": "x", "relevant": relevant}))
    return root


def test_native_queries_may_grade_their_documents(tmp_path: Path) -> None:
    dataset = load_dataset(write_native(tmp_path / "graded", {"a": 2, "b": 0}))

    (query,) = dataset.queries
    assert query.relevant == frozenset({"a"})
    assert query.gains() == {"a": 2}


@pytest.mark.parametrize(
    ("relevant", "message"),
    [
        ({"a": "high"}, "grades must be integers"),
        ({"a": True}, "grades must be integers"),
        ({"a": 1.5}, "grades must be integers"),
        ({"a": 0}, "no document with a grade above 0"),
        ({}, "non-empty"),
        ({"z": 1}, "unknown document ids"),
    ],
)
def test_bad_native_grades_are_rejected(tmp_path: Path, relevant: object, message: str) -> None:
    with pytest.raises(DatasetError, match=message):
        load_dataset(write_native(tmp_path / "bad", relevant))


def test_grades_are_part_of_the_fingerprint() -> None:
    docs = (Document("a", "", "alpha"), Document("b", "", "beta"))

    def fingerprint(grades: tuple[tuple[str, int], ...]) -> str:
        query = Query("q", "x", RELEVANT, grades)
        return dataset_fingerprint(Dataset("t", docs, (query,)))["queries"]

    binary = fingerprint(())
    # Unit grades are binary labels, so reports saved before grades existed stay comparable.
    assert fingerprint((("a", 1), ("b", 1))) == binary
    assert fingerprint((("a", 3), ("b", 1))) != binary
    assert fingerprint((("a", 3), ("b", 1))) != fingerprint((("a", 1), ("b", 3)))
