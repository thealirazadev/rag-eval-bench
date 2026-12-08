"""Ranking metrics over documents.

Recall and MRR use binary relevance. nDCG also takes relevance grades: a document's gain is its
grade (linear gain, as trec_eval and BEIR's evaluation compute it), and without grades every
relevant document has gain 1.

Retrievers return chunks; a document's rank is the rank of its first chunk, so a document split
into many chunks cannot crowd the top k and inflate scores.

When a retriever gives several documents exactly the same score, their order is arbitrary (it
falls back to corpus order or id order), so a metric that trusts it rewards or punishes a
retriever for how documents happen to be named. A ``Ranking`` keeps such documents together as
one tied group, and every metric here returns its expected value over all orders of each group
(McSherry and Najork, 2008). A plain sequence of ids is a ranking without ties.
"""

import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass

from ragbench.chunking import Chunk


@dataclass(frozen=True)
class Ranking:
    """Documents in rank order, as groups of documents the retriever scored equally."""

    groups: tuple[tuple[str, ...], ...]

    @classmethod
    def strict(cls, doc_ids: Sequence[str]) -> "Ranking":
        """A ranking without ties: every document is its own group."""
        return cls(tuple((doc_id,) for doc_id in doc_ids))

    @property
    def documents(self) -> list[str]:
        return [doc_id for group in self.groups for doc_id in group]

    def __len__(self) -> int:
        return sum(len(group) for group in self.groups)


Ranked = Sequence[str] | Ranking


def ranked_documents(chunks: Sequence[Chunk]) -> list[str]:
    """Document ids in the order of their first chunk."""
    return list(dict.fromkeys(chunk.doc_id for chunk in chunks))


def rank_scored_chunks(scored: Sequence[tuple[Chunk, float]]) -> Ranking:
    """Group documents by the score of their best chunk; ``scored`` must be sorted best first."""
    groups: list[list[str]] = []
    seen: set[str] = set()
    last_score: float | None = None
    for chunk, score in scored:
        if chunk.doc_id in seen:
            continue
        seen.add(chunk.doc_id)
        if groups and score == last_score:
            groups[-1].append(chunk.doc_id)
        else:
            groups.append([chunk.doc_id])
        last_score = score
    return Ranking(tuple(tuple(group) for group in groups))


def _groups(ranked: Ranked) -> tuple[tuple[str, ...], ...]:
    if isinstance(ranked, Ranking):
        return ranked.groups
    # A repeated id counts once, at its first position, so no metric can exceed 1.
    return Ranking.strict(list(dict.fromkeys(ranked))).groups


def _spans(ranked: Ranked, relevant: frozenset[str], k: int) -> Iterator[tuple[int, int, int]]:
    """(first position, size, relevant documents) of each group that starts within the top k."""
    start = 1
    for group in _groups(ranked):
        if start > k:
            return
        yield start, len(group), sum(doc_id in relevant for doc_id in group)
        start += len(group)


def _discount(position: int) -> float:
    return 1.0 / math.log2(position + 1)


def recall_at_k(ranked: Ranked, relevant: frozenset[str], k: int) -> float:
    if not relevant:
        return 0.0
    # Of a group cut by the k boundary, each document is in the top k with equal probability.
    found = sum(
        hits * min(size, k - start + 1) / size for start, size, hits in _spans(ranked, relevant, k)
    )
    return found / len(relevant)


def mrr_at_k(ranked: Ranked, relevant: frozenset[str], k: int) -> float:
    for start, size, hits in _spans(ranked, relevant, k):
        if not hits:
            continue
        # Shuffled uniformly, the group's first relevant document lands ``offset`` places in
        # with probability C(size - 1 - offset, hits - 1) / C(size, hits).
        orders = math.comb(size, hits)
        return sum(
            math.comb(size - 1 - offset, hits - 1) / orders / (start + offset)
            for offset in range(min(size - hits, k - start) + 1)
        )
    return 0.0


def ndcg_at_k(
    ranked: Ranked, relevant: frozenset[str], k: int, grades: Mapping[str, int] | None = None
) -> float:
    """nDCG@k; ``grades`` maps relevant documents to their grade (missing means 1)."""
    gains = {doc_id: (grades or {}).get(doc_id, 1) for doc_id in relevant}
    dcg = 0.0
    start = 1
    for group in _groups(ranked):
        if start > k:
            break
        # Shuffled uniformly, each position of a tied group holds the group's mean gain.
        gain = sum(gains.get(doc_id, 0) for doc_id in group) / len(group)
        if gain:
            dcg += gain * sum(
                _discount(p) for p in range(start, min(start + len(group) - 1, k) + 1)
            )
        start += len(group)
    best = sorted(gains.values(), reverse=True)[:k]
    ideal = sum(gain * _discount(rank) for rank, gain in enumerate(best, 1))
    return dcg / ideal if ideal else 0.0
