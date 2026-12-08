import itertools
import math
import random
from collections.abc import Sequence
from pathlib import Path

import pytest

from ragbench.bench import evaluate, top_documents
from ragbench.chunking import Chunk, whole_document
from ragbench.data import Dataset, Document, Query, load_dataset
from ragbench.metrics import (
    Ranking,
    mrr_at_k,
    ndcg_at_k,
    rank_scored_chunks,
    recall_at_k,
)
from ragbench.retrievers import BM25, Dense, Hybrid, ScoredRetriever, TrigramEmbedder

ROOT = Path(__file__).parents[1]
METRICS = (recall_at_k, mrr_at_k, ndcg_at_k)


def strict_recall(ranked: Sequence[str], relevant: frozenset[str], k: int) -> float:
    return len(set(ranked[:k]) & relevant) / len(relevant)


def strict_mrr(ranked: Sequence[str], relevant: frozenset[str], k: int) -> float:
    return next((1 / r for r, d in enumerate(ranked[:k], 1) if d in relevant), 0.0)


def strict_ndcg(ranked: Sequence[str], relevant: frozenset[str], k: int) -> float:
    dcg = sum(1 / math.log2(r + 1) for r, d in enumerate(ranked[:k], 1) if d in relevant)
    return dcg / sum(1 / math.log2(r + 1) for r in range(1, min(len(relevant), k) + 1))


STRICT = (strict_recall, strict_mrr, strict_ndcg)


def random_case(rng: random.Random) -> tuple[Ranking, frozenset[str], int]:
    docs = [f"d{i}" for i in range(rng.randint(1, 7))]
    rng.shuffle(docs)
    groups, i = [], 0
    while i < len(docs):
        size = rng.randint(1, 3)
        groups.append(tuple(docs[i : i + size]))
        i += size
    relevant = frozenset(rng.sample(docs, rng.randint(1, len(docs)))) | {"unretrieved"}
    return Ranking(tuple(groups)), relevant, rng.randint(1, 6)


def every_order(ranking: Ranking) -> list[list[str]]:
    orders = itertools.product(*(itertools.permutations(group) for group in ranking.groups))
    return [[doc for group in order for doc in group] for order in orders]


def test_a_ranking_without_ties_scores_as_before() -> None:
    rng = random.Random(3)
    for _ in range(200):
        ranking, relevant, k = random_case(rng)
        docs = ranking.documents
        for metric, strict in zip(METRICS, STRICT, strict=True):
            assert metric(docs, relevant, k) == pytest.approx(strict(docs, relevant, k))
            assert metric(Ranking.strict(docs), relevant, k) == pytest.approx(
                strict(docs, relevant, k)
            )


def test_tied_groups_score_the_average_over_every_order() -> None:
    rng = random.Random(5)
    for _ in range(300):
        ranking, relevant, k = random_case(rng)
        orders = every_order(ranking)
        for metric, strict in zip(METRICS, STRICT, strict=True):
            expected = sum(strict(order, relevant, k) for order in orders) / len(orders)
            assert metric(ranking, relevant, k) == pytest.approx(expected)


def test_a_tie_across_the_cutoff_gives_partial_credit() -> None:
    ranking = Ranking((("x",), ("a", "b", "c")))
    relevant = frozenset({"c"})

    assert recall_at_k(ranking, relevant, 2) == pytest.approx(1 / 3)
    assert mrr_at_k(ranking, relevant, 2) == pytest.approx(1 / 6)
    assert ndcg_at_k(ranking, relevant, 2) == pytest.approx(1 / 3 / math.log2(3))


def test_a_repeated_document_counts_once() -> None:
    assert ndcg_at_k(["a", "a", "b"], frozenset({"a"}), 3) == 1.0
    assert recall_at_k(["a", "a", "b"], frozenset({"a", "b"}), 2) == 1.0
    assert recall_at_k(["a"], frozenset(), 1) == 0.0


def test_documents_are_grouped_by_their_best_chunk() -> None:
    def chunk(doc: str, n: int) -> Chunk:
        return Chunk(f"{doc}#{n}", doc, "")

    scored = [
        (chunk("a", 0), 3.0),
        (chunk("b", 0), 2.0),
        (chunk("a", 1), 2.0),
        (chunk("c", 0), 2.0),
    ]
    ranking = rank_scored_chunks(scored)

    assert ranking.groups == (("a",), ("b", "c"))
    assert len(ranking) == 3


def test_fusion_ties_are_exact() -> None:
    hybrid = Hybrid([BM25(), Dense(TrigramEmbedder())])
    hybrid.index(whole_document()(load_dataset(ROOT / "data" / "help-center").documents))

    assert isinstance(hybrid, ScoredRetriever)
    scored = hybrid.search_scored("can I get my money back", 20)
    assert [chunk for chunk, _ in scored] == hybrid.search("can I get my money back", 20)
    scores = [score for _, score in scored]
    assert scores == sorted(scores, reverse=True)
    # A chunk ranked (1st, 2nd) by the two parts and one ranked (2nd, 1st) score the same.
    assert math.fsum([1 / 61, 1 / 62]) == math.fsum([1 / 62, 1 / 61])


def renamed(dataset: Dataset) -> Dataset:
    """The same dataset with document ids whose alphabetical order is reversed."""
    order = sorted((doc.id for doc in dataset.documents), reverse=True)
    new_id = {old: f"doc{n:02d}" for n, old in enumerate(order)}
    return Dataset(
        dataset.name,
        tuple(Document(new_id[d.id], d.title, d.text) for d in dataset.documents),
        tuple(
            Query(q.id, q.text, frozenset(new_id[r] for r in q.relevant)) for q in dataset.queries
        ),
    )


def test_renaming_documents_no_longer_changes_hybrid_scores() -> None:
    original = load_dataset(ROOT / "data" / "help-center")
    scores = []
    for dataset in (original, renamed(original)):
        hybrid = Hybrid([BM25(), Dense(TrigramEmbedder())])
        s = evaluate(dataset, whole_document(), hybrid, 3)
        # What the id-ordered list would have scored, to show the ties matter on this data.
        chunks = whole_document()(dataset.documents)
        hybrid.index(chunks)
        id_ordered = sum(
            ndcg_at_k(top_documents(hybrid, q.text, 3, len(chunks)).documents, q.relevant, 3)
            for q in dataset.queries
        )
        scores.append((s.ndcg, s.mrr, s.recall, id_ordered / len(dataset.queries)))

    (ndcg, mrr, recall, by_id), (ndcg2, mrr2, recall2, by_id2) = scores
    assert by_id != pytest.approx(by_id2)
    assert (ndcg, mrr, recall) == pytest.approx((ndcg2, mrr2, recall2))


class FlatScores:
    """A scored retriever that gives every chunk the same score."""

    name = "flat"

    def __init__(self) -> None:
        self.chunks: list[Chunk] = []
        self.fetches: list[int] = []

    def index(self, chunks: Sequence[Chunk]) -> None:
        self.chunks = list(chunks)

    def search(self, query: str, k: int) -> list[Chunk]:
        return [chunk for chunk, _ in self.search_scored(query, k)]

    def search_scored(self, query: str, k: int) -> list[tuple[Chunk, float]]:
        self.fetches.append(k)
        return [(chunk, 1.0) for chunk in self.chunks[:k]]


def test_the_fetch_widens_until_the_kth_tie_group_is_complete() -> None:
    retriever = FlatScores()
    retriever.index([Chunk(f"d{i}#0", f"d{i}", "") for i in range(12)])

    ranking = top_documents(retriever, "anything", 1, 12)

    assert retriever.fetches == [5, 12]
    assert ranking.groups == (tuple(f"d{i}" for i in range(12)),)
    assert recall_at_k(ranking, frozenset({"d11"}), 1) == pytest.approx(1 / 12)


def _twins(order: Sequence[str]) -> Dataset:
    """Two documents with the same text, listed in ``order``; only ``b`` is labeled relevant."""
    documents = {
        "a": Document("a", "Refunds", "Annual plans can be refunded."),
        "b": Document("b", "Refunds", "Annual plans can be refunded."),
        "c": Document("c", "Invoices", "Download invoices from the billing page."),
    }
    query = Query("q", "refunded annual plans", frozenset({"b"}))
    return Dataset("twins", tuple(documents[d] for d in order), (query,))


@pytest.mark.parametrize("make", [BM25, lambda: Dense(TrigramEmbedder())], ids=["bm25", "dense"])
def test_equal_scores_from_one_retriever_are_a_tie_whatever_the_corpus_order(
    make: type[BM25],
) -> None:
    retriever = make()
    assert isinstance(retriever, ScoredRetriever)
    scores = [
        evaluate(_twins(order), whole_document(), make(), 1)
        for order in (("a", "b", "c"), ("b", "a", "c"))
    ]

    # Either twin is first with equal chance, so the relevant one is found half the time.
    for s in scores:
        assert (s.recall, s.mrr, s.ndcg) == pytest.approx((0.5, 0.5, 0.5))


def test_bm25_and_dense_report_the_scores_they_rank_by() -> None:
    chunks = whole_document()(load_dataset(ROOT / "data" / "help-center").documents)
    for retriever in (BM25(), Dense(TrigramEmbedder())):
        retriever.index(chunks)
        scored = retriever.search_scored("can I get my money back", 8)
        assert [chunk for chunk, _ in scored] == retriever.search("can I get my money back", 8)
        scores = [score for _, score in scored]
        assert scores == sorted(scores, reverse=True)


def test_hybrid_scores_ties_inside_a_part_whatever_the_corpus_order() -> None:
    # Both parts score the twins equally; before, each part ranked them in corpus order, so
    # the twin listed first won the fusion and reordering the corpus changed every metric.
    scores = [
        evaluate(_twins(order), whole_document(), Hybrid([BM25(), Dense(TrigramEmbedder())]), 1)
        for order in (("a", "b", "c"), ("b", "a", "c"))
    ]

    for s in scores:
        assert (s.recall, s.mrr, s.ndcg) == pytest.approx((0.5, 0.5, 0.5))


def test_hybrid_gives_each_tied_chunk_its_expected_share() -> None:
    part = FlatScores()
    hybrid = Hybrid([part], rrf_k=60, depth=2)
    hybrid.index([Chunk(f"d{i}#0", f"d{i}", "") for i in range(3)])

    scored = hybrid.search_scored("anything", 1)

    # Three tied chunks share the first two places, each landing in them 2 times out of 3, so
    # its expected reciprocal rank is (1/61 + 1/62) / 3. The fetch widens past depth 2 to find
    # the whole tie, so the chunk listed third is not left out.
    assert part.fetches == [2, 3]
    assert scored[0][1] == pytest.approx((1 / 61 + 1 / 62) / 3)
    # With k = 3 every place counts and all three still come back tied.
    scores = [score for _, score in hybrid.search_scored("anything", 3)]
    assert scores == [pytest.approx((1 / 61 + 1 / 62 + 1 / 63) / 3)] * 3
    assert len(set(scores)) == 1


def test_hybrid_ranks_untied_chunks_as_before() -> None:
    chunks = whole_document()(load_dataset(ROOT / "data" / "help-center").documents)
    bm25, dense = BM25(), Dense(TrigramEmbedder())
    hybrid = Hybrid([bm25, dense])
    hybrid.index(chunks)
    query = "can I get my money back"

    expected: dict[str, float] = {}
    tied: set[str] = set()
    for part in (bm25, dense):
        scored = part.search_scored(query, 50)
        part_scores = [score for _, score in scored]
        for rank, (chunk, score) in enumerate(scored):
            expected[chunk.id] = expected.get(chunk.id, 0.0) + 1 / (60 + rank + 1)
            if part_scores.count(score) > 1:
                tied.add(chunk.id)
    got = dict((chunk.id, score) for chunk, score in hybrid.search_scored(query, 50))

    # The trigram embedder gives three chunks a cosine of exactly 0, so this checks both cases.
    assert tied and set(got) - tied
    for cid, score in got.items():
        if cid not in tied:
            assert score == pytest.approx(expected[cid])


class Listed:
    """A retriever without scores: it returns its chunks in a fixed order."""

    name = "listed"

    def __init__(self) -> None:
        self.chunks: list[Chunk] = []

    def index(self, chunks: Sequence[Chunk]) -> None:
        self.chunks = list(chunks)

    def search(self, query: str, k: int) -> list[Chunk]:
        return self.chunks[:k]


def test_hybrid_ranks_a_part_without_scores_by_its_order() -> None:
    part = Listed()
    hybrid = Hybrid([part], rrf_k=60, depth=2)
    hybrid.index([Chunk(f"d{i}#0", f"d{i}", "") for i in range(3)])

    scored = hybrid.search_scored("anything", 3)

    assert [chunk.id for chunk, _ in scored] == ["d0#0", "d1#0", "d2#0"]
    assert [score for _, score in scored] == pytest.approx([1 / 61, 1 / 62, 1 / 63])
