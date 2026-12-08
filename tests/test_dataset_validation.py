import json
from collections.abc import Sequence
from pathlib import Path

import pytest

from ragbench.data import DatasetError, load_beir, load_dataset


def write(directory: Path, documents: Sequence[object], queries: Sequence[object]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "documents.jsonl").write_text("\n".join(json.dumps(d) for d in documents))
    (directory / "queries.jsonl").write_text("\n".join(json.dumps(q) for q in queries))
    return directory


GOOD_DOC = {"id": "a", "title": "A", "text": "alpha"}
GOOD_QUERY = {"id": "q", "text": "alpha", "relevant": ["a"]}


@pytest.mark.parametrize(
    ("documents", "queries", "message"),
    [
        ([GOOD_DOC, {"title": "no id", "text": "x"}], [GOOD_QUERY], r"documents\.jsonl:2: 'id'"),
        ([GOOD_DOC, [1, 2]], [GOOD_QUERY], r"documents\.jsonl:2: expected a JSON object"),
        ([{"id": "a"}], [GOOD_QUERY], r"documents\.jsonl:1: 'text' must be a string"),
        ([{"id": "a", "text": None}], [GOOD_QUERY], "'text' must be a string"),
        ([GOOD_DOC, GOOD_DOC], [GOOD_QUERY], r"documents\.jsonl:2: duplicate document id 'a'"),
        ([GOOD_DOC], [GOOD_QUERY, GOOD_QUERY], "duplicate query id 'q'"),
        ([GOOD_DOC], [{"id": "q", "relevant": ["a"]}], r"queries\.jsonl:1: 'text'"),
        ([GOOD_DOC], [{"text": "x", "relevant": ["a"]}], r"queries\.jsonl:1: 'id'"),
        ([GOOD_DOC], [{"id": "q", "text": "x", "relevant": [["a"]]}], "must list document"),
        ([GOOD_DOC], [{"id": "q", "text": "x", "relevant": "a"}], "non-empty list"),
        ([GOOD_DOC], [], r"queries\.jsonl: no queries"),
    ],
)
def test_malformed_rows_are_dataset_errors_with_their_line(
    tmp_path: Path, documents: list[object], queries: list[object], message: str
) -> None:
    with pytest.raises(DatasetError, match=message):
        load_dataset(write(tmp_path / "d", documents, queries))


def test_numeric_ids_and_missing_titles_are_accepted(tmp_path: Path) -> None:
    dataset = load_dataset(
        write(
            tmp_path / "d",
            [{"id": 7, "text": "alpha"}, {"id": "b", "title": None, "text": "beta"}],
            [{"id": 1, "text": "alpha", "relevant": [7]}],
        )
    )

    assert [(d.id, d.title) for d in dataset.documents] == [("7", ""), ("b", "")]
    assert dataset.queries[0].id == "1" and dataset.queries[0].relevant == frozenset({"7"})


def beir(root: Path, corpus: Sequence[object], qrels: str) -> Path:
    (root / "qrels").mkdir(parents=True)
    (root / "corpus.jsonl").write_text("\n".join(json.dumps(r) for r in corpus))
    (root / "queries.jsonl").write_text(json.dumps({"_id": "q1", "text": "alpha"}))
    (root / "qrels" / "test.tsv").write_text(qrels)
    return root


def test_beir_rejects_duplicate_corpus_ids(tmp_path: Path) -> None:
    corpus = [{"_id": "d1", "text": "alpha"}, {"_id": "d1", "text": "again"}]
    with pytest.raises(DatasetError, match=r"corpus\.jsonl:2: duplicate document id 'd1'"):
        load_beir(beir(tmp_path / "b", corpus, "q1\td1\t1\n"))


def test_beir_qrels_may_contain_blank_lines(tmp_path: Path) -> None:
    root = beir(
        tmp_path / "b",
        [{"_id": "d1", "text": "alpha"}],
        "query-id\tcorpus-id\tscore\n\nq1\td1\t1\n\n",
    )

    assert load_beir(root).queries[0].relevant == frozenset({"d1"})
