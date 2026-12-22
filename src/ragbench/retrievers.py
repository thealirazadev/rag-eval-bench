"""Retrievers: BM25, dense (cosine over embeddings), and hybrid (reciprocal rank fusion)."""

import datetime
import email.utils
import hashlib
import heapq
import math
import operator
import random
import re
import time
from collections import Counter
from collections.abc import Iterator, Sequence
from typing import Protocol, runtime_checkable

import httpx

from ragbench.chunking import Chunk

_WORD = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "how",
        "i",
        "in",
        "is",
        "it",
        "my",
        "of",
        "on",
        "or",
        "the",
        "to",
        "was",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "you",
        "your",
    }
)


def tokenize(text: str) -> list[str]:
    return [w for w in _WORD.findall(text.lower()) if w not in _STOPWORDS]


class Retriever(Protocol):
    name: str

    def index(self, chunks: Sequence[Chunk]) -> None: ...

    def search(self, query: str, k: int) -> list[Chunk]: ...


@runtime_checkable
class PreparesQueries(Protocol):
    """Optional retriever capability: see every query once before the first search.

    Retrievers that embed queries implement it to embed them in a few batched calls instead of
    one call per search. The benchmark calls it inside the timed loop, so ms/query still counts
    the embedding work.
    """

    def prepare(self, queries: Sequence[str]) -> None: ...


class BM25:
    name = "bm25"

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self._chunks: list[Chunk] = []
        # term -> [(chunk index, term frequency)], so a search touches only matching chunks.
        self._postings: dict[str, list[tuple[int, int]]] = {}
        self._idf: dict[str, float] = {}
        # Per-chunk length normaliser k1 * (1 - b + b * length / avg_len), computed once.
        self._norms: list[float] = []

    def index(self, chunks: Sequence[Chunk]) -> None:
        self._chunks = list(chunks)
        tfs = [Counter(tokenize(c.text)) for c in self._chunks]
        lengths = [sum(tf.values()) for tf in tfs]
        n = len(tfs)
        avg_len = sum(lengths) / max(n, 1)
        self._postings = {}
        for i, tf in enumerate(tfs):
            for term, count in tf.items():
                self._postings.setdefault(term, []).append((i, count))
        self._idf = {
            t: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self._postings.items()
        }
        self._norms = [
            self.k1 * (1 - self.b + self.b * length / (avg_len or 1)) for length in lengths
        ]

    def search(self, query: str, k: int) -> list[Chunk]:
        return [chunk for chunk, _ in self.search_scored(query, k)]

    def search_scored(self, query: str, k: int) -> list[tuple[Chunk, float]]:
        """Chunks with a positive score and their scores, best first.

        Chunks with equal scores (duplicate passages, or the same term counts at the same
        length) come back in corpus order; evaluation reads the scores and scores them as a tie.
        """
        scores: dict[int, float] = {}
        # Query terms in order, repeats included, so each chunk's sum adds up exactly as a
        # full scan would.
        for t in tokenize(query):
            idf = self._idf.get(t)
            if idf is None:
                continue
            for i, tf in self._postings[t]:
                gain = idf * tf * (self.k1 + 1) / (tf + self._norms[i])
                scores[i] = scores.get(i, 0.0) + gain
        top = heapq.nsmallest(
            k, ((score, i) for i, score in scores.items() if score > 0), key=_best_first
        )
        return [(self._chunks[i], score) for score, i in top]


def _best_first(pair: tuple[float, int]) -> tuple[float, int]:
    """Sort key: highest score first, then lowest chunk index, for a stable ranking."""
    return -pair[0], pair[1]


class Embedder(Protocol):
    name: str

    def embed(self, texts: Sequence[str], kind: str) -> list[list[float]]: ...


class TrigramEmbedder:
    """Deterministic local embedder: hashed character trigrams of each word.

    It matches morphology ("refund" and "refunds") that BM25 misses, needs no network, and gives
    a reproducible baseline. It is not a semantic model.
    """

    name = "trigram"

    def __init__(self, dim: int = 1024) -> None:
        self.dim = dim

    def embed(self, texts: Sequence[str], kind: str) -> list[list[float]]:
        return [self._one(text) for text in texts]

    def _one(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for word in tokenize(text):
            padded = f"#{word}#"
            for i in range(len(padded) - 2):
                h = hashlib.blake2b(padded[i : i + 3].encode(), digest_size=4).digest()
                vector[int.from_bytes(h, "big") % self.dim] += 1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]


class CachedEmbedder:
    """Remembers document embeddings so each distinct chunk text is embedded once per run.

    Retrievers that share an embedder (``dense:voyage`` and ``hybrid:voyage`` over the same
    chunks) then pay for the corpus once, and repeated texts inside a batch are sent once.
    Queries pass straight through: every evaluation embeds its own queries inside the timed loop,
    so ms/query stays comparable across retrievers.
    """

    def __init__(self, inner: Embedder) -> None:
        self.inner = inner
        self.name = inner.name
        self._documents: dict[str, list[float]] = {}

    def embed(self, texts: Sequence[str], kind: str) -> list[list[float]]:
        if kind == "query":
            return self.inner.embed(texts, kind)
        missing = list(dict.fromkeys(t for t in texts if t not in self._documents))
        if missing:
            vectors = self.inner.embed(missing, kind)
            if len(vectors) != len(missing):
                raise EmbeddingError(
                    f"{self.name} returned {len(vectors)} vectors for {len(missing)} texts"
                )
            self._documents.update(zip(missing, vectors, strict=True))
        return [self._documents[t] for t in texts]


class EmbeddingError(Exception):
    """The embedding API could not be reached or refused the request."""


class VoyageEmbedder:
    """Voyage AI embeddings, batched, with retries on rate limits and server errors.

    429 and 5xx responses and transport failures (timeouts, dropped connections) are retried with
    exponential backoff and jitter, honouring ``Retry-After`` when the API sends it. Other errors
    fail at once. Responses are checked to hold exactly one embedding per input text.
    """

    url = "https://api.voyageai.com/v1/embeddings"
    batch_size = 128
    # Voyage also caps the tokens in one request (120K for voyage-3-large, 320K for voyage-3.5),
    # and 128 whole documents easily pass that, failing the run part way through with a 400.
    # Batches are cut at this many characters as well: about 80K tokens at three characters a
    # token, under the smallest cap. A longer text goes alone and the API truncates it.
    max_batch_chars = 240_000
    retryable_statuses = frozenset({429, 500, 502, 503, 504})
    max_retry_after = 120.0

    def __init__(
        self,
        api_key: str,
        model: str = "voyage-3.5",
        *,
        max_retries: int = 5,
        backoff: float = 1.0,
        max_backoff: float = 30.0,
    ) -> None:
        self.name = f"voyage:{model}"
        self._model = model
        self._client = httpx.Client(timeout=60, headers={"Authorization": f"Bearer {api_key}"})
        self.max_retries, self.backoff, self.max_backoff = max_retries, backoff, max_backoff
        self._sleep = time.sleep
        self._random = random.Random()

    def embed(self, texts: Sequence[str], kind: str) -> list[list[float]]:
        input_type = "query" if kind == "query" else "document"
        vectors: list[list[float]] = []
        for batch in self._batches(texts):
            vectors.extend(self._embed_batch(batch, input_type))
        return vectors

    def _batches(self, texts: Sequence[str]) -> Iterator[list[str]]:
        """Consecutive runs of texts within both the count and the character limit."""
        batch: list[str] = []
        chars = 0
        for text in texts:
            if batch and (
                len(batch) == self.batch_size or chars + len(text) > self.max_batch_chars
            ):
                yield batch
                batch, chars = [], 0
            batch.append(text)
            chars += len(text)
        if batch:
            yield batch

    def _embed_batch(self, batch: list[str], input_type: str) -> list[list[float]]:
        payload = {"input": batch, "model": self._model, "input_type": input_type}
        attempts = self.max_retries + 1
        tried = f"after {attempts} attempt{'s' if attempts > 1 else ''}"
        for attempt in range(attempts):
            last = attempt == attempts - 1
            try:
                response = self._client.post(self.url, json=payload)
            except httpx.TransportError as exc:
                if last:
                    raise EmbeddingError(f"Voyage API unreachable {tried}: {exc}") from exc
                self._sleep(self._delay(attempt, None))
                continue
            if response.status_code == 200:
                return _parse_embeddings(response, len(batch))
            if response.status_code not in self.retryable_statuses:
                raise EmbeddingError(_describe_failure(response))
            if last:
                raise EmbeddingError(f"{_describe_failure(response)} {tried}")
            self._sleep(self._delay(attempt, response.headers.get("retry-after")))
        raise AssertionError("unreachable")  # pragma: no cover

    def _delay(self, attempt: int, retry_after: str | None) -> float:
        """Seconds to wait before the next attempt: the server's hint, else jittered backoff."""
        hinted = _parse_retry_after(retry_after)
        if hinted is not None:
            return min(hinted, self.max_retry_after)
        ceiling = min(self.max_backoff, self.backoff * 2.0**attempt)
        return ceiling / 2 + self._random.uniform(0, ceiling / 2)


def _parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        when = email.utils.parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=datetime.UTC)
    return max(0.0, (when - datetime.datetime.now(datetime.UTC)).total_seconds())


def _describe_failure(response: httpx.Response) -> str:
    message = f"Voyage API returned HTTP {response.status_code}"
    if response.status_code in (401, 403):
        return message + " (check VOYAGE_API_KEY)"
    try:
        detail = response.json().get("detail")
    except (ValueError, AttributeError):
        detail = None
    if isinstance(detail, str) and detail:
        message += f": {detail[:200]}"
    return message


def _parse_embeddings(response: httpx.Response, expected: int) -> list[list[float]]:
    """One vector per input, in input order, or an EmbeddingError naming what was wrong."""
    try:
        data = response.json()["data"]
    except (ValueError, KeyError, TypeError) as exc:
        raise EmbeddingError("Voyage API returned a response without a 'data' list") from exc
    if not isinstance(data, list):
        raise EmbeddingError("Voyage API returned a response without a 'data' list")
    by_index: dict[int, list[float]] = {}
    for item in data:
        index = item.get("index") if isinstance(item, dict) else None
        vector = item.get("embedding") if isinstance(item, dict) else None
        if not isinstance(index, int) or not isinstance(vector, list):
            raise EmbeddingError("Voyage API returned a malformed embedding entry")
        by_index[index] = vector
    if sorted(by_index) != list(range(expected)):
        raise EmbeddingError(f"Voyage API returned {len(data)} embeddings for {expected} texts")
    return [by_index[i] for i in range(expected)]


class Dense:
    def __init__(self, embedder: Embedder) -> None:
        self.embedder = embedder
        self.name = f"dense:{embedder.name}"
        self._chunks: list[Chunk] = []
        self._vectors: list[list[float]] = []
        self._queries: dict[str, list[float]] = {}

    def index(self, chunks: Sequence[Chunk]) -> None:
        self._chunks = list(chunks)
        self._vectors = self.embedder.embed([c.text for c in self._chunks], "document")
        self._queries = {}
        lengths = sorted({len(v) for v in self._vectors})
        if len(lengths) > 1:
            raise EmbeddingError(
                f"{self.embedder.name} returned document vectors of different lengths {lengths}"
            )

    def prepare(self, queries: Sequence[str]) -> None:
        """Embed every query in batched calls; searches for these texts then reuse the vectors."""
        pending = list(dict.fromkeys(q for q in queries if q not in self._queries))
        if pending:
            vectors = self.embedder.embed(pending, "query")
            if len(vectors) != len(pending):
                raise EmbeddingError(
                    f"{self.embedder.name} returned {len(vectors)} vectors "
                    f"for {len(pending)} queries"
                )
            self._queries.update(zip(pending, vectors, strict=True))

    def _query_vector(self, query: str) -> list[float]:
        vector = self._queries.get(query)
        if vector is None:
            vector = self._queries[query] = self.embedder.embed([query], "query")[0]
        return vector

    def search(self, query: str, k: int) -> list[Chunk]:
        return [chunk for chunk, _ in self.search_scored(query, k)]

    def search_scored(self, query: str, k: int) -> list[tuple[Chunk, float]]:
        """Chunks and their cosine scores, best first; equal scores come back in corpus order."""
        q = self._query_vector(query)
        if self._vectors and len(q) != len(self._vectors[0]):
            raise EmbeddingError(
                f"{self.embedder.name} returned a query vector of {len(q)} dimensions, "
                f"documents {len(self._vectors[0])}"
            )
        # map(mul) adds the same products in the same order as a zip loop, about 2.5x faster.
        scores = [sum(map(operator.mul, q, v)) for v in self._vectors]
        top = heapq.nsmallest(k, range(len(scores)), key=lambda i: (-scores[i], i))
        return [(self._chunks[i], scores[i]) for i in top]


@runtime_checkable
class ScoredRetriever(Retriever, Protocol):
    """A retriever that also reports scores, so evaluation can see which results are tied."""

    def search_scored(self, query: str, k: int) -> list[tuple[Chunk, float]]: ...


class Hybrid:
    """Reciprocal rank fusion of several retrievers: robust without tuning score scales."""

    def __init__(self, parts: Sequence[Retriever], rrf_k: int = 60, depth: int = 50) -> None:
        self.parts = list(parts)
        self.rrf_k, self.depth = rrf_k, depth
        self.name = "hybrid(" + "+".join(p.name for p in self.parts) + ")"
        self._total = 0

    def index(self, chunks: Sequence[Chunk]) -> None:
        self._total = len(chunks)
        for part in self.parts:
            part.index(chunks)

    def prepare(self, queries: Sequence[str]) -> None:
        for part in self.parts:
            if isinstance(part, PreparesQueries):
                part.prepare(queries)

    def search(self, query: str, k: int) -> list[Chunk]:
        return [chunk for chunk, _ in self.search_scored(query, k)]

    def search_scored(self, query: str, k: int) -> list[tuple[Chunk, float]]:
        """Chunks with their fused scores, best first.

        Fusion ties often: a chunk ranked (1st, 2nd) by the parts scores exactly the same as one
        ranked (2nd, 1st). The order inside a tie falls back to chunk id, so evaluation reads
        the scores and treats tied chunks as unordered instead of trusting that order.

        A part that reports scores can tie too (duplicate passages, for example). Its tied
        chunks are not ranked in corpus order: each gets the reciprocal rank it would get on
        average if the tie were broken at random (see ``_part_shares``).
        """
        contributions: dict[str, list[float]] = {}
        by_id: dict[str, Chunk] = {}
        # Each part must rank at least k chunks, or a large k could never be filled.
        depth = max(self.depth, k)
        for part in self.parts:
            for chunk, share in self._part_shares(part, query, depth):
                contributions.setdefault(chunk.id, []).append(share)
                by_id[chunk.id] = chunk
        # fsum is exactly rounded, so equal rank sets give equal scores whatever the part order.
        scores = {cid: math.fsum(shares) for cid, shares in contributions.items()}
        ranked = sorted(scores, key=lambda cid: (-scores[cid], cid))
        return [(by_id[cid], scores[cid]) for cid in ranked[:k]]

    def _part_shares(self, part: Retriever, query: str, depth: int) -> list[tuple[Chunk, float]]:
        """Each chunk one part ranks in its top ``depth``, with its reciprocal-rank share.

        For a part that reports scores, chunks with equal scores form a group that fills ranks
        ``start`` to ``end - 1``. Broken at random, each member would take each of those ranks
        equally often, and only ranks below ``depth`` count, so each member gets the mean of
        ``1 / (rrf_k + rank + 1)`` over the group's ranks below ``depth``, divided by the group
        size. The fetch widens until the group crossing ``depth`` is complete, so the members
        the part happens to list after ``depth`` get their share too.
        """
        if not isinstance(part, ScoredRetriever):
            return [
                (chunk, 1.0 / (self.rrf_k + rank + 1))
                for rank, chunk in enumerate(part.search(query, depth))
            ]
        fetch = depth
        while True:
            scored = part.search_scored(query, fetch)
            exhausted = len(scored) < fetch or 0 < self._total <= fetch
            if exhausted or scored[-1][1] < scored[depth - 1][1]:
                break
            fetch = min(fetch * 4, self._total) if self._total else fetch * 4
        shares: list[tuple[Chunk, float]] = []
        start = 0
        while start < len(scored) and start < depth:
            end = start + 1
            while end < len(scored) and scored[end][1] == scored[start][1]:
                end += 1
            ranks = [1.0 / (self.rrf_k + rank + 1) for rank in range(start, min(end, depth))]
            share = math.fsum(ranks) / (end - start)
            shares.extend((chunk, share) for chunk, _ in scored[start:end])
            start = end
        return shares
