"""``ragbench compare`` pairs two saved runs of the same data, configuration by configuration."""

import copy
import json
import random
from pathlib import Path
from typing import Any

import pytest

from ragbench.bench import run
from ragbench.cli import main
from ragbench.compare import ReportError, compare, load_report, to_markdown
from ragbench.data import Dataset, Document, Query
from ragbench.report import build_report


def synthetic(scores: dict[str, list[float]], k: int = 3) -> dict[str, Any]:
    queries = len(next(iter(scores.values())))
    return {
        "report_format": 1,
        "dataset": {"corpus_fingerprint": "sha256:c", "queries_fingerprint": "sha256:q"},
        "query_ids": [f"q{i}" for i in range(queries)],
        "results": [
            {
                "chunker": "paragraph",
                "retriever": name,
                "k": k,
                "ndcg": sum(values) / queries,
                "per_query": {"ndcg": values},
            }
            for name, values in scores.items()
        ],
    }


def noisy(seed: int, shift: float = 0.0) -> list[float]:
    rng = random.Random(seed)
    return [min(1.0, max(0.0, rng.uniform(0.3, 0.9) + shift)) for _ in range(300)]


def write(path: Path, report: dict[str, Any]) -> str:
    path.write_text(json.dumps(report), encoding="utf-8")
    return str(path)


def test_real_changes_are_called_and_noise_is_not() -> None:
    base = synthetic({"bm25": noisy(1), "dense": noisy(2), "hybrid": noisy(3)})
    new = synthetic({"bm25": noisy(1, 0.2), "dense": noisy(2, -0.2), "hybrid": noisy(3)})

    verdicts = {c.retriever: c.verdict for c in compare(base, new).changes}

    assert verdicts == {"bm25": "better", "dense": "worse", "hybrid": "no clear change"}


def test_a_run_compared_with_itself_has_no_change(tmp_path: Path) -> None:
    docs = (
        Document("refunds", "Refunds", "Annual plans are refunded within 14 days."),
        Document("sso", "Single sign-on", "SAML single sign-on works with Okta."),
    )
    queries = (
        Query("q1", "money back on a yearly plan", frozenset({"refunds"})),
        Query("q2", "okta login", frozenset({"sso"})),
    )
    data = Dataset("tiny", docs, queries)
    report = build_report(data, run(data, [{"type": "document"}], ["bm25", "dense:trigram"], k=2))
    path = write(tmp_path / "run.json", report)

    comparison = compare(load_report(Path(path)), load_report(Path(path)))

    assert [c.verdict for c in comparison.changes] == ["no clear change"] * 2
    assert all(c.delta == 0 for c in comparison.changes)
    assert main(["compare", path, path, "--fail-on-worse"]) == 0


def test_cli_gate_fails_only_when_asked(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    base = write(tmp_path / "base.json", synthetic({"bm25": noisy(1)}))
    new = write(tmp_path / "new.json", synthetic({"bm25": noisy(1, -0.3)}))

    assert main(["compare", base, new]) == 0
    assert "| paragraph | bm25 |" in capsys.readouterr().out
    assert main(["compare", base, new, "--fail-on-worse"]) == 1


def test_unmatched_configurations_are_listed() -> None:
    base = synthetic({"bm25": noisy(1), "dense": noisy(2)})
    new = synthetic({"bm25": noisy(1), "hybrid": noisy(3)})

    comparison = compare(base, new)
    table = to_markdown(comparison)

    assert [c.retriever for c in comparison.changes] == ["bm25"]
    assert "only in the base report: paragraph / dense" in table
    assert "only in the new report: paragraph / hybrid" in table


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda r: r["dataset"].update(corpus_fingerprint="sha256:x"), "different corpus"),
        (lambda r: r["dataset"].update(queries_fingerprint="sha256:x"), "different queries"),
        (lambda r: r["query_ids"].reverse(), "different order"),
        (lambda r: r["results"][0].update(k=5), "k differs"),
        (lambda r: r["results"][0]["per_query"]["ndcg"].pop(), "cut"),
        (lambda r: r.pop("query_ids"), "missing a field"),
        (lambda r: r["results"][0].pop("ndcg"), "missing a field"),
        (lambda r: r["results"][0].pop("k"), "missing a field"),
        (lambda r: r["results"][0]["per_query"]["ndcg"].__setitem__(0, "x"), "must be numbers"),
        (lambda r: r["results"][0].update(ndcg=None), "must be numbers"),
        (lambda r: r["results"][0].update(k="3"), "k must be an integer"),
    ],
)
def test_reports_that_cannot_be_paired_are_refused(edit: Any, message: str) -> None:
    base = synthetic({"bm25": noisy(1)})
    new = copy.deepcopy(base)
    edit(new)

    with pytest.raises(ReportError, match=message):
        compare(base, new)


def test_unknown_metric_is_refused() -> None:
    report = synthetic({"bm25": noisy(1)})

    with pytest.raises(ReportError, match="unknown metric"):
        compare(report, report, "map")


def test_unreadable_files_exit_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    good = write(tmp_path / "good.json", synthetic({"bm25": noisy(1)}))
    other = write(tmp_path / "other.json", {"report_format": 99})
    broken = tmp_path / "broken.json"
    broken.write_text("{", encoding="utf-8")

    assert main(["compare", good, other]) == 2
    assert "not a ragbench report" in capsys.readouterr().err
    assert main(["compare", good, str(broken)]) == 2
    assert main(["compare", good, str(tmp_path / "missing.json")]) == 2
    assert "cannot read report" in capsys.readouterr().err
