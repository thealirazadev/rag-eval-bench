import json
from collections.abc import Sequence
from pathlib import Path

import httpx
import pytest

from ragbench import bench
from ragbench.bench import run
from ragbench.chunking import whole_document
from ragbench.data import Dataset, Document, Query, load_dataset
from ragbench.retrievers import (
    BM25,
    CachedEmbedder,
    Dense,
    EmbeddingError,
    Hybrid,
    PreparesQueries,
    TrigramEmbedder,
    VoyageEmbedder,
)

ROOT = Path(__file__).parents[1]


class Counting:
    """Trigram vectors, recording every call so tests can count requests."""

    name = "counting"

    def __init__(self) -> None:
        self.calls: list[tuple[str, int]] = []
        self._inner = TrigramEmbedder()

    def embed(self, texts: Sequence[str], kind: str) -> list[list[float]]:
        self.calls.append((kind, len(texts)))
        return self._inner.embed(texts, kind)


class Short(Counting):
    def embed(self, texts: Sequence[str], kind: str) -> list[list[float]]:
        return super().embed(texts, kind)[:-1]


def dataset() -> Dataset:
    docs = tuple(Document(f"d{i}", f"Title {i}", f"topic{i} words here") for i in range(6))
    queries = tuple(Query(f"q{i}", f"topic{i}", frozenset({f"d{i}"})) for i in range(6))
    return Dataset("synthetic", docs, queries)


def test_a_run_embeds_queries_in_one_batch_per_evaluation(monkeypatch: pytest.MonkeyPatch) -> None:
    counting = Counting()
    monkeypatch.setattr(bench, "make_embedder", lambda name: counting)

    results = run(
        dataset(),
        [{"name": "doc", "type": "document"}, {"name": "fixed", "type": "fixed", "size": 2}],
        ["bm25", "dense:counting", "hybrid:counting"],
        k=2,
    )

    queries = [n for kind, n in counting.calls if kind == "query"]
    documents = [kind for kind, _ in counting.calls if kind == "document"]
    # Two chunkers times two embedding retrievers, each embedding all six queries at once.
    assert queries == [6, 6, 6, 6]
    # Dense and hybrid share the cached corpus: one document call per chunker.
    assert len(documents) == 2
    assert all(r.recall == 1.0 for r in results)


def test_cached_embedder_sends_each_distinct_document_once() -> None:
    counting = Counting()
    cached = CachedEmbedder(counting)

    first = cached.embed(["a", "b", "a"], "document")
    second = cached.embed(["b", "c"], "document")
    cached.embed(["q", "q"], "query")

    assert counting.calls == [("document", 2), ("document", 1), ("query", 2)]
    assert first[0] == first[2] and first[1] == second[0]
    assert cached.name == "counting"


def test_dense_falls_back_to_embedding_unprepared_queries_once() -> None:
    counting = Counting()
    dense = Dense(counting)
    dense.index(whole_document()(dataset().documents))
    dense.prepare(["topic1", "topic2", "topic1"])

    assert dense.search("topic1", 1)[0].doc_id == "d1"
    dense.search("topic3", 1)
    dense.search("topic3", 1)

    assert [c for c in counting.calls if c[0] == "query"] == [("query", 2), ("query", 1)]


def test_reindexing_forgets_prepared_queries() -> None:
    counting = Counting()
    dense = Dense(counting)
    dense.prepare(["topic1"])
    dense.index(whole_document()(dataset().documents))
    dense.search("topic1", 1)

    assert [c for c in counting.calls if c[0] == "query"] == [("query", 1), ("query", 1)]


def test_hybrid_prepares_only_the_parts_that_embed_queries() -> None:
    counting = Counting()
    hybrid = Hybrid([BM25(), Dense(counting)])
    hybrid.index(whole_document()(dataset().documents))

    hybrid.prepare(["topic1", "topic2"])
    hybrid.search("topic1", 2)

    assert isinstance(hybrid, PreparesQueries) and not isinstance(BM25(), PreparesQueries)
    assert [c for c in counting.calls if c[0] == "query"] == [("query", 2)]


def test_an_embedder_returning_too_few_vectors_is_an_error() -> None:
    with pytest.raises(EmbeddingError, match="1 vectors for 2"):
        CachedEmbedder(Short()).embed(["a", "b"], "document")
    with pytest.raises(EmbeddingError, match="1 vectors for 2 queries"):
        Dense(Short()).prepare(["a", "b"])


class ShortQueries(Counting):
    """Query vectors one dimension shorter than document vectors, as a wrong model would give."""

    def embed(self, texts: Sequence[str], kind: str) -> list[list[float]]:
        vectors = super().embed(texts, kind)
        return [v[:-1] for v in vectors] if kind == "query" else vectors


class Ragged(Counting):
    def embed(self, texts: Sequence[str], kind: str) -> list[list[float]]:
        vectors = super().embed(texts, kind)
        return [vectors[0][:-1], *vectors[1:]]


def test_vectors_of_different_lengths_are_an_embedding_error() -> None:
    chunks = whole_document()(dataset().documents)
    dense = Dense(ShortQueries())
    dense.index(chunks)
    with pytest.raises(EmbeddingError, match="1023 dimensions, documents 1024"):
        dense.search("topic1", 2)
    with pytest.raises(EmbeddingError, match="document vectors of different lengths"):
        Dense(Ragged()).index(chunks)


def test_dense_scores_are_the_dot_products() -> None:
    chunks = whole_document()(dataset().documents)
    trigram = TrigramEmbedder()
    dense = Dense(trigram)
    dense.index(chunks)

    scored = dense.search_scored("topic1 words", len(chunks))

    q = trigram.embed(["topic1 words"], "query")[0]
    texts = [c.text for c in chunks]
    vectors = {c.id: v for c, v in zip(chunks, trigram.embed(texts, "d"), strict=True)}
    for chunk, score in scored:
        assert score == sum(a * b for a, b in zip(q, vectors[chunk.id], strict=True))
    assert scored[0][0].doc_id == "d1"


def test_voyage_requests_no_longer_scale_with_queries(monkeypatch: pytest.MonkeyPatch) -> None:
    requests: list[tuple[str, int]] = []
    trigram = TrigramEmbedder()

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append((body["input_type"], len(body["input"])))
        vectors = trigram.embed(body["input"], body["input_type"])
        return httpx.Response(
            200, json={"data": [{"index": i, "embedding": v} for i, v in enumerate(vectors)]}
        )

    class MockVoyage(VoyageEmbedder):
        def __init__(self, api_key: str, model: str = "voyage-3.5") -> None:
            super().__init__(api_key, model)
            self._client = httpx.Client(transport=httpx.MockTransport(handler))

    monkeypatch.setenv("VOYAGE_API_KEY", "vk")
    monkeypatch.setattr(bench, "VoyageEmbedder", MockVoyage)
    help_center = load_dataset(ROOT / "data" / "help-center")

    run(help_center, [{"type": "paragraph", "max_words": 40}], ["dense:voyage", "hybrid:voyage"], 3)

    # One corpus request shared by both retrievers, then one query batch for each of them;
    # previously this was two corpus requests plus at least one request per query per retriever.
    assert requests == [("document", 17), ("query", 20), ("query", 20)]
