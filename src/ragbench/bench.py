"""Run every (chunker, retriever) pair over a dataset and average the metrics per query."""

import os
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field, replace

from ragbench.chunking import Chunk, Chunker, build_chunker
from ragbench.data import Dataset
from ragbench.metrics import (
    Ranking,
    mrr_at_k,
    ndcg_at_k,
    rank_scored_chunks,
    ranked_documents,
    recall_at_k,
)
from ragbench.retrievers import (
    BM25,
    CachedEmbedder,
    Dense,
    Embedder,
    Hybrid,
    PreparesQueries,
    Retriever,
    ScoredRetriever,
    TrigramEmbedder,
    VoyageEmbedder,
)
from ragbench.stats import confidence_interval, ties_with_best


@dataclass(frozen=True)
class Result:
    chunker: str
    retriever: str
    chunks: int
    recall: float
    mrr: float
    ndcg: float
    ms_per_query: float
    k: int
    ndcg_ci: tuple[float, float] = (0.0, 0.0)
    # True when the paired difference from the best nDCG is not clearly different from zero.
    ties_best: bool = False
    per_query_ndcg: tuple[float, ...] = field(default=(), repr=False)
    recall_ci: tuple[float, float] = (0.0, 0.0)
    mrr_ci: tuple[float, float] = (0.0, 0.0)
    per_query_recall: tuple[float, ...] = field(default=(), repr=False)
    per_query_mrr: tuple[float, ...] = field(default=(), repr=False)

    def as_dict(self) -> dict[str, object]:
        data = asdict(self)
        for name in ("per_query_recall", "per_query_mrr", "per_query_ndcg"):
            data.pop(name)
        for name in ("recall_ci", "mrr_ci", "ndcg_ci"):
            data[name] = list(data[name])
        return data


def make_embedder(name: str) -> Embedder:
    if name == "trigram":
        return TrigramEmbedder()
    provider, _, model = name.partition(":")
    if provider == "voyage" and (model or name == "voyage"):
        key = os.environ.get("VOYAGE_API_KEY", "")
        if not key:
            raise ValueError("VOYAGE_API_KEY is required for voyage embedders")
        return VoyageEmbedder(key, model or "voyage-3.5")
    raise ValueError(f"unknown embedder {name!r}; use trigram, voyage or voyage:<model>")


def make_retriever(
    spec: str, embedder_factory: Callable[[str], Embedder] = make_embedder
) -> Callable[[], Retriever]:
    """Specs: ``bm25``, ``dense:<embedder>``, or ``hybrid:<embedder>`` (BM25 plus dense).

    ``embedder_factory`` turns an embedder name into an embedder; ``run`` passes one that shares
    a cached embedder between every retriever using the same name.
    """

    def build() -> Retriever:
        if spec == "bm25":
            return BM25()
        kind, _, embedder = spec.partition(":")
        if kind == "dense":
            return Dense(embedder_factory(embedder or "trigram"))
        if kind == "hybrid":
            return Hybrid([BM25(), Dense(embedder_factory(embedder or "trigram"))])
        raise ValueError(f"unknown retriever {spec!r}")

    return build


def shared_embedders() -> Callable[[str], Embedder]:
    """An embedder factory that builds each named embedder once and caches its documents."""
    built: dict[str, Embedder] = {}

    def factory(name: str) -> Embedder:
        if name not in built:
            built[name] = CachedEmbedder(make_embedder(name))
        return built[name]

    return factory


@dataclass(frozen=True)
class Scores:
    chunks: int
    recall: float
    mrr: float
    ndcg: float
    ms_per_query: float
    per_query_ndcg: tuple[float, ...]
    per_query_recall: tuple[float, ...] = ()
    per_query_mrr: tuple[float, ...] = ()


def top_documents(retriever: Retriever, query: str, k: int, total_chunks: int) -> Ranking:
    """Documents in rank order, fetching more chunks until k distinct documents are found.

    Starts at 5k chunks and widens until there are k documents or every chunk has been fetched,
    so a chunker that splits one document into many chunks cannot leave the top k short. For a
    retriever that reports scores, documents with equal scores form one tied group, and the
    fetch also widens until the group holding the k-th document is complete.
    """
    fetch = k * 5
    while True:
        if isinstance(retriever, ScoredRetriever):
            scored = retriever.search_scored(query, fetch)
            ranking = rank_scored_chunks(scored)
            exhausted = len(scored) < fetch or fetch >= total_chunks
            if exhausted or (len(ranking) >= k and _closes_kth_group(ranking, scored, k)):
                return ranking
        else:
            documents = ranked_documents(retriever.search(query, fetch))
            if len(documents) >= k or fetch >= total_chunks:
                return Ranking.strict(documents)
        fetch = min(fetch * 4, total_chunks)


def _closes_kth_group(ranking: Ranking, scored: Sequence[tuple[Chunk, float]], k: int) -> bool:
    """Whether the fetched chunks already run past the score of the k-th document."""
    kth = ranking.documents[k - 1]
    kth_score = next(score for chunk, score in scored if chunk.doc_id == kth)
    return scored[-1][1] < kth_score


def evaluate(dataset: Dataset, chunker: Chunker, retriever: Retriever, k: int) -> Scores:
    chunks = chunker(dataset.documents)
    retriever.index(chunks)
    recalls: list[float] = []
    mrrs: list[float] = []
    ndcgs: list[float] = []
    started = time.perf_counter()
    if isinstance(retriever, PreparesQueries):
        retriever.prepare([query.text for query in dataset.queries])
    for query in dataset.queries:
        ranked = top_documents(retriever, query.text, k, len(chunks))
        recalls.append(recall_at_k(ranked, query.relevant, k))
        mrrs.append(mrr_at_k(ranked, query.relevant, k))
        ndcgs.append(ndcg_at_k(ranked, query.relevant, k, query.gains()))
    elapsed_ms = (time.perf_counter() - started) * 1000
    n = len(dataset.queries) or 1
    return Scores(
        len(chunks),
        sum(recalls) / n,
        sum(mrrs) / n,
        sum(ndcgs) / n,
        elapsed_ms / n,
        tuple(ndcgs),
        per_query_recall=tuple(recalls),
        per_query_mrr=tuple(mrrs),
    )


def run(
    dataset: Dataset,
    chunkers: Sequence[dict[str, object]],
    retrievers: Sequence[str],
    k: int = 5,
) -> list[Result]:
    results = []
    embedders = shared_embedders()
    for chunk_spec in chunkers:
        chunker = build_chunker(chunk_spec)
        label = str(chunk_spec.get("name") or chunk_spec.get("type", "document"))
        for spec in retrievers:
            s = evaluate(dataset, chunker, make_retriever(spec, embedders)(), k)
            results.append(
                Result(
                    label,
                    spec,
                    s.chunks,
                    s.recall,
                    s.mrr,
                    s.ndcg,
                    s.ms_per_query,
                    k,
                    confidence_interval(s.per_query_ndcg),
                    per_query_ndcg=s.per_query_ndcg,
                    recall_ci=confidence_interval(s.per_query_recall),
                    mrr_ci=confidence_interval(s.per_query_mrr),
                    per_query_recall=s.per_query_recall,
                    per_query_mrr=s.per_query_mrr,
                )
            )
    return _mark_ties(results)


def _mark_ties(results: list[Result]) -> list[Result]:
    """Flag configurations the queries cannot separate from the best one.

    All configurations are judged together with one simultaneous bound, so the chance that any
    of them is called worse by noise alone stays at 5% however many are compared.
    """
    ties = ties_with_best([r.per_query_ndcg for r in results])
    return [replace(r, ties_best=tie) for r, tie in zip(results, ties, strict=True)]


def _with_interval(value: float, interval: tuple[float, float]) -> str:
    low, high = interval
    return f"{value:.3f} ({low:.3f}-{high:.3f})"


def to_markdown(results: Sequence[Result]) -> str:
    k = results[0].k if results else 5
    lines = [
        f"| chunking | retriever | chunks | recall@{k} (95% CI) | MRR@{k} (95% CI) "
        f"| nDCG@{k} (95% CI) | vs best | ms/query |",
        "|---|---|---:|---:|---:|---:|---|---:|",
    ]
    for r in sorted(results, key=lambda r: (-r.ndcg, r.chunker, r.retriever)):
        lines.append(
            f"| {r.chunker} | {r.retriever} | {r.chunks} | {_with_interval(r.recall, r.recall_ci)} "
            f"| {_with_interval(r.mrr, r.mrr_ci)} | {_with_interval(r.ndcg, r.ndcg_ci)} "
            f"| {'tie' if r.ties_best else 'worse'} | {r.ms_per_query:.2f} |"
        )
    lines.append(
        "\n'tie': these queries cannot separate it from the best configuration. 'worse': its "
        "nDCG gap to the best is larger than noise explains, judged with one 95% bootstrap "
        "bound for all rows together (at most a 5% chance that any row is wrongly marked worse)."
    )
    return "\n".join(lines)
