"""Compare two JSON reports of the same dataset, configuration by configuration.

A change to a chunker's settings or to the code is judged by pairing each configuration's
per-query scores in the base report with the same queries in the new one. Reports of different
documents, labels, or query order are refused: their per-query scores do not pair. Every
configuration is judged with one simultaneous 95% bound, so comparing nine of them does not make
it likely that an unchanged one is called better or worse.
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ragbench.report import REPORT_FORMAT
from ragbench.stats import simultaneous_change_bound

METRICS = {"ndcg": "nDCG", "mrr": "MRR", "recall": "recall"}


class ReportError(ValueError):
    """A report that cannot be read or cannot be compared with the other one."""


@dataclass(frozen=True)
class Change:
    chunker: str
    retriever: str
    k: int
    base: float
    new: float
    bound: float

    @property
    def delta(self) -> float:
        return self.new - self.base

    @property
    def verdict(self) -> str:
        if self.delta - self.bound > 1e-12:
            return "better"
        if self.delta + self.bound < -1e-12:
            return "worse"
        return "no clear change"


@dataclass(frozen=True)
class Comparison:
    metric: str
    changes: tuple[Change, ...]
    only_base: tuple[str, ...]
    only_new: tuple[str, ...]


def load_report(path: Path) -> dict[str, Any]:
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ReportError(f"{path}: cannot read report ({exc})") from exc
    if not isinstance(report, dict) or report.get("report_format") != REPORT_FORMAT:
        raise ReportError(f"{path}: not a ragbench report (format {REPORT_FORMAT})")
    return report


def _is_number(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _rows(report: dict[str, Any], metric: str) -> dict[str, tuple[dict[str, Any], list[float]]]:
    """Each configuration's row and per-query scores, checked before any arithmetic on them."""
    queries = len(report["query_ids"])
    rows = {}
    for row in report["results"]:
        name = f"{row['chunker']} / {row['retriever']}"
        scores = row["per_query"][metric]
        if not isinstance(scores, list) or len(scores) != queries:
            raise ReportError(f"{name}: per-query scores are cut")
        if not _is_number(row[metric]) or not all(_is_number(score) for score in scores):
            raise ReportError(f"{name}: {metric} scores must be numbers")
        if not isinstance(row["k"], int) or isinstance(row["k"], bool):
            raise ReportError(f"{name}: k must be an integer")
        rows[name] = (row, scores)
    return rows


def compare(base: dict[str, Any], new: dict[str, Any], metric: str = "ndcg") -> Comparison:
    """Pair the configurations both reports ran, refusing reports of different data."""
    if metric not in METRICS:
        raise ReportError(f"unknown metric {metric!r}; use one of {', '.join(METRICS)}")
    try:
        for part in ("corpus", "queries"):
            key = f"{part}_fingerprint"
            if base["dataset"][key] != new["dataset"][key]:
                raise ReportError(f"the reports scored different {part}, so they cannot be paired")
        if base["query_ids"] != new["query_ids"]:
            raise ReportError("the reports list their queries in a different order")
        before, after = _rows(base, metric), _rows(new, metric)
    except (KeyError, TypeError) as exc:
        raise ReportError(f"a report is missing a field ({exc})") from exc

    shared = [name for name in before if name in after]
    for name in shared:
        if before[name][0]["k"] != after[name][0]["k"]:
            raise ReportError(f"{name}: k differs between the reports")
    differences = [
        [b - a for a, b in zip(before[name][1], after[name][1], strict=True)] for name in shared
    ]
    bound = simultaneous_change_bound(differences)
    changes = tuple(
        Change(
            chunker=before[name][0]["chunker"],
            retriever=before[name][0]["retriever"],
            k=before[name][0]["k"],
            base=before[name][0][metric],
            new=after[name][0][metric],
            bound=bound,
        )
        for name in shared
    )
    return Comparison(
        metric=metric,
        changes=changes,
        only_base=tuple(name for name in before if name not in after),
        only_new=tuple(name for name in after if name not in before),
    )


def to_markdown(comparison: Comparison) -> str:
    label = METRICS[comparison.metric]
    k = comparison.changes[0].k if comparison.changes else 0
    lines = [
        f"| chunking | retriever | base {label}@{k} | new {label}@{k} | change (95% bound) "
        "| verdict |",
        "|---|---|---:|---:|---:|---|",
    ]
    for c in sorted(comparison.changes, key=lambda c: (c.delta, c.chunker, c.retriever)):
        lines.append(
            f"| {c.chunker} | {c.retriever} | {c.base:.3f} | {c.new:.3f} "
            f"| {c.delta:+.3f} (±{c.bound:.3f}) | {c.verdict} |"
        )
    lines += _unmatched("only in the base report", comparison.only_base)
    lines += _unmatched("only in the new report", comparison.only_new)
    return "\n".join(lines)


def _unmatched(title: str, names: Sequence[str]) -> list[str]:
    return [f"\n{title}: {', '.join(names)}"] if names else []
