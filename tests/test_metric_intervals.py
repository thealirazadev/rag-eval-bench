"""Recall@k and MRR@k get the same seeded bootstrap interval as nDCG@k."""

from ragbench.bench import Result, run, to_markdown
from ragbench.data import Dataset, Document, Query
from ragbench.stats import confidence_interval


def mixed_dataset() -> Dataset:
    # Ten queries BM25 answers at rank 1 and ten whose relevant document shares no term with
    # the query, so every metric's per-query scores vary and its interval has width.
    docs = [Document(f"hit{i}", "", f"token{i}a token{i}b") for i in range(10)]
    docs += [Document(f"miss{i}", "", f"unrelated{i} words{i}") for i in range(10)]
    queries = [Query(f"h{i}", f"token{i}a", frozenset({f"hit{i}"})) for i in range(10)]
    queries += [Query(f"m{i}", f"nothing{i}", frozenset({f"miss{i}"})) for i in range(10)]
    return Dataset("mixed", tuple(docs), tuple(queries))


def test_every_metric_gets_an_interval_from_its_own_per_query_scores() -> None:
    (result,) = run(mixed_dataset(), [{"type": "document"}], ["bm25"], k=3)

    assert result.per_query_recall == (1.0,) * 10 + (0.0,) * 10
    assert result.per_query_mrr == result.per_query_recall
    assert result.recall == result.mrr == 0.5
    assert result.recall_ci == confidence_interval(result.per_query_recall)
    assert result.mrr_ci == confidence_interval(result.per_query_mrr)
    assert result.ndcg_ci == confidence_interval(result.per_query_ndcg)
    for value, (low, high) in [
        (result.recall, result.recall_ci),
        (result.mrr, result.mrr_ci),
        (result.ndcg, result.ndcg_ci),
    ]:
        assert low < value < high


def test_recall_and_mrr_intervals_differ_when_their_scores_do() -> None:
    # The relevant document comes second for every query: recall@3 is 1 throughout, so its
    # interval collapses at 1, while MRR@3 is 0.5 throughout and its interval sits at 0.5.
    docs = [Document(f"d{i}", "", f"word{i} word{i} word{i}") for i in range(6)]
    docs += [Document(f"r{i}", "", f"word{i} padding filler extra") for i in range(6)]
    queries = tuple(Query(f"q{i}", f"word{i}", frozenset({f"r{i}"})) for i in range(6))

    (result,) = run(Dataset("second", tuple(docs), queries), [{"type": "document"}], ["bm25"], k=3)

    assert result.recall_ci == (1.0, 1.0)
    assert result.mrr_ci == (0.5, 0.5)


def test_json_and_table_carry_all_three_intervals() -> None:
    (result,) = run(mixed_dataset(), [{"type": "document"}], ["bm25"], k=3)
    data = result.as_dict()

    assert data["recall_ci"] == list(result.recall_ci)
    assert data["mrr_ci"] == list(result.mrr_ci)
    assert data["ndcg_ci"] == list(result.ndcg_ci)
    assert not any(key.startswith("per_query") for key in data)

    table = to_markdown([result])
    assert "recall@3 (95% CI)" in table and "MRR@3 (95% CI)" in table
    low, high = result.recall_ci
    assert f"| {result.recall:.3f} ({low:.3f}-{high:.3f}) |" in table


def test_results_built_without_recall_or_mrr_scores_still_serialise() -> None:
    result = Result("doc", "bm25", 1, 1.0, 1.0, 1.0, 0.1, 1, per_query_ndcg=(1.0,))

    assert result.as_dict()["recall_ci"] == [0.0, 0.0]
    assert "| 1.000 (0.000-0.000) |" in to_markdown([result])
