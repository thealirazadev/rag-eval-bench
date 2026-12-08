"""The JSON report: results plus what is needed to compare two runs fairly.

A mean and an interval are not enough to compare runs made on different days. Two runs can only
be compared query by query (the paired comparison the table uses) if both report per-query
scores in a known query order, and only mean the same thing if they scored the same documents
and labels. The report therefore carries the query ids, every configuration's per-query scores
in that order, and a fingerprint of the dataset's content.
"""

import hashlib
import json
from collections.abc import Sequence
from importlib import metadata

from ragbench.bench import Result
from ragbench.data import Dataset, Query
from ragbench.stats import RESAMPLES, SEED

REPORT_FORMAT = 1


def _digest(value: object) -> str:
    canonical = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _labels(query: Query) -> list[object]:
    labels: list[object] = [query.id, query.text, sorted(query.relevant)]
    gains = query.gains()
    # Binary labels hash as they did before grades existed, so older reports stay comparable.
    if any(gain != 1 for gain in gains.values()):
        labels.append(sorted(gains.items()))
    return labels


def dataset_fingerprint(dataset: Dataset) -> dict[str, str]:
    """Content hashes of the corpus, the labeled queries, and both together.

    They cover what the scores depend on (ids, titles, texts, relevance labels, and order, which
    decides ties) and nothing else, so a dataset copied, moved, renamed, or re-serialised keeps
    its fingerprint, and any edit to a document or a label changes it.
    """
    corpus = _digest([[doc.id, doc.title, doc.text] for doc in dataset.documents])
    queries = _digest([_labels(q) for q in dataset.queries])
    return {"fingerprint": _digest([corpus, queries]), "corpus": corpus, "queries": queries}


def _version() -> str:
    try:
        return metadata.version("rag-eval-bench")
    except metadata.PackageNotFoundError:  # pragma: no cover - only when run from a bare checkout
        return "unknown"


def build_report(dataset: Dataset, results: Sequence[Result]) -> dict[str, object]:
    """The ``--json`` output. ``per_query`` lists follow the order of ``query_ids``."""
    fingerprints = dataset_fingerprint(dataset)
    return {
        "report_format": REPORT_FORMAT,
        "ragbench_version": _version(),
        "dataset": {
            "name": dataset.name,
            "documents": len(dataset.documents),
            "queries": len(dataset.queries),
            "fingerprint": fingerprints["fingerprint"],
            "corpus_fingerprint": fingerprints["corpus"],
            "queries_fingerprint": fingerprints["queries"],
        },
        "bootstrap": {"resamples": RESAMPLES, "seed": SEED, "level": 0.95},
        "query_ids": [query.id for query in dataset.queries],
        "results": [
            {
                **r.as_dict(),
                "per_query": {
                    "recall": list(r.per_query_recall),
                    "mrr": list(r.per_query_mrr),
                    "ndcg": list(r.per_query_ndcg),
                },
            }
            for r in results
        ],
    }
