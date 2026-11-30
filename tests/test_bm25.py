import math
import random
from collections import Counter

import pytest

from ragbench.chunking import Chunk
from ragbench.retrievers import BM25, tokenize


def full_scan(
    chunks: list[Chunk], query: str, k: int, k1: float = 1.5, b: float = 0.75
) -> list[str]:
    """Textbook BM25 over every chunk: the reference the inverted index must reproduce."""
    tfs = [Counter(tokenize(c.text)) for c in chunks]
    n = len(tfs)
    df: Counter[str] = Counter(term for tf in tfs for term in tf)
    idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
    avg_len = sum(sum(tf.values()) for tf in tfs) / max(n, 1)
    scored = []
    for i, tf in enumerate(tfs):
        length = sum(tf.values())
        score = 0.0
        for t in tokenize(query):
            if t in tf:
                norm = tf[t] + k1 * (1 - b + b * length / (avg_len or 1))
                score += idf[t] * tf[t] * (k1 + 1) / norm
        if score > 0:
            scored.append((score, i))
    scored.sort(key=lambda pair: (-pair[0], pair[1]))
    return [chunks[i].id for _, i in scored[:k]]


@pytest.mark.parametrize("seed", range(5))
def test_inverted_index_ranks_exactly_like_a_full_scan(seed: int) -> None:
    rng = random.Random(seed)
    vocab = [f"t{i}" for i in range(60)]
    chunks = [
        Chunk(f"c{i}", f"d{i // 2}", " ".join(rng.choices(vocab, k=rng.randint(1, 30))))
        for i in range(120)
    ]
    # Duplicate chunk texts produce exact score ties, which must break by position.
    chunks += [Chunk(f"dup{i}", f"x{i}", chunks[i].text) for i in range(10)]
    retriever = BM25()
    retriever.index(chunks)

    for _ in range(40):
        words = rng.choices([*vocab, "unseen", "the"], k=rng.randint(1, 6))
        query = " ".join(words + words[:1])  # a repeated term counts twice
        for k in (1, 5, 500):
            assert [c.id for c in retriever.search(query, k)] == full_scan(chunks, query, k)


def test_reindexing_replaces_the_previous_corpus() -> None:
    retriever = BM25()
    retriever.index([Chunk("a#0", "a", "alpha beta")])
    retriever.index([Chunk("b#0", "b", "gamma")])

    assert retriever.search("alpha", 5) == []
    assert [c.id for c in retriever.search("gamma", 5)] == ["b#0"]


def test_an_empty_index_returns_nothing() -> None:
    retriever = BM25()
    retriever.index([])

    assert retriever.search("anything", 3) == []
    assert BM25().search("not indexed", 3) == []
