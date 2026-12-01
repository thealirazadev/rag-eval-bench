"""The JSON report carries per-query scores, query ids, and a dataset fingerprint."""

import json
from dataclasses import replace
from pathlib import Path

from ragbench.bench import run
from ragbench.cli import main
from ragbench.data import Dataset, Document, Query, load_dataset
from ragbench.report import REPORT_FORMAT, build_report, dataset_fingerprint
from ragbench.stats import paired_difference_interval

ROOT = Path(__file__).parents[1]


def dataset() -> Dataset:
    docs = (
        Document("refunds", "Refunds", "Annual plans are refunded within 14 days."),
        Document("sso", "Single sign-on", "SAML single sign-on works with Okta."),
        Document("export", "Export", "Download every invoice as CSV."),
    )
    queries = (
        Query("q1", "money back on a yearly plan", frozenset({"refunds"})),
        Query("q2", "okta login", frozenset({"sso"})),
        Query("q3", "invoice csv", frozenset({"export"})),
    )
    return Dataset("tiny", docs, queries)


def test_per_query_scores_follow_the_query_ids_and_match_the_means() -> None:
    data = dataset()
    results = run(data, [{"type": "document"}], ["bm25", "dense:trigram"], k=2)

    report = build_report(data, results)

    assert report["report_format"] == REPORT_FORMAT
    assert report["query_ids"] == ["q1", "q2", "q3"]
    assert report["bootstrap"] == {"resamples": 2000, "seed": 13, "level": 0.95}
    rows = report["results"]
    assert isinstance(rows, list) and len(rows) == 2
    for row, result in zip(rows, results, strict=True):
        per_query = row["per_query"]
        assert per_query == {
            "recall": list(result.per_query_recall),
            "mrr": list(result.per_query_mrr),
            "ndcg": list(result.per_query_ndcg),
        }
        for metric in ("recall", "mrr", "ndcg"):
            assert len(per_query[metric]) == 3
            assert sum(per_query[metric]) / 3 == row[metric]


def test_two_saved_runs_can_be_compared_query_by_query(tmp_path: Path) -> None:
    # The point of saving per-query scores: a later run can be paired against an earlier one.
    data = dataset()
    saved = []
    for name, retriever in [("first", "bm25"), ("second", "dense:trigram")]:
        path = tmp_path / f"{name}.json"
        report = build_report(data, run(data, [{"type": "document"}], [retriever], k=2))
        path.write_text(json.dumps(report), encoding="utf-8")
        saved.append(json.loads(path.read_text(encoding="utf-8")))
    earlier, later = saved

    assert earlier["dataset"]["fingerprint"] == later["dataset"]["fingerprint"]
    assert earlier["query_ids"] == later["query_ids"]
    a = earlier["results"][0]["per_query"]["ndcg"]
    b = later["results"][0]["per_query"]["ndcg"]
    low, high = paired_difference_interval(a, b)
    assert low <= sum(x - y for x, y in zip(a, b, strict=True)) / 3 <= high


def test_fingerprint_tracks_content_not_location_or_name() -> None:
    data = dataset()
    base = dataset_fingerprint(data)

    assert base["fingerprint"].startswith("sha256:") and len(base["fingerprint"]) == 71
    assert dataset_fingerprint(replace(data, name="copied-elsewhere")) == base

    edited_doc = replace(
        data,
        documents=(replace(data.documents[0], text="Refunds take 30 days."), *data.documents[1:]),
    )
    changed = dataset_fingerprint(edited_doc)
    assert changed["corpus"] != base["corpus"]
    assert changed["queries"] == base["queries"]
    assert changed["fingerprint"] != base["fingerprint"]

    relabeled = replace(
        data, queries=(replace(data.queries[0], relevant=frozenset({"sso"})), *data.queries[1:])
    )
    changed = dataset_fingerprint(relabeled)
    assert changed["corpus"] == base["corpus"]
    assert changed["queries"] != base["queries"]

    dropped = replace(data, queries=data.queries[:2])
    assert dataset_fingerprint(dropped)["fingerprint"] != base["fingerprint"]

    reordered = replace(data, documents=tuple(reversed(data.documents)))
    assert dataset_fingerprint(reordered)["corpus"] != base["corpus"]


def test_fingerprint_ignores_label_order_and_handles_unicode() -> None:
    doc = Document("café", "Crème", "naïve façade")
    a = Dataset("u", (doc, Document("b", "", "x")), (Query("q", "q", frozenset({"café", "b"})),))
    b = Dataset("u", a.documents, (Query("q", "q", frozenset({"b", "café"})),))

    assert dataset_fingerprint(a) == dataset_fingerprint(b)


def test_cli_json_matches_the_bundled_dataset(tmp_path: Path) -> None:
    out = tmp_path / "nested" / "results.json"

    assert main(["run", str(ROOT / "bench.yaml"), "--json", str(out)]) == 0

    report = json.loads(out.read_text(encoding="utf-8"))
    bundled = load_dataset(ROOT / "data" / "help-center")
    assert report["dataset"]["name"] == "help-center"
    assert report["dataset"]["documents"] == 14 and report["dataset"]["queries"] == 20
    assert report["dataset"]["fingerprint"] == dataset_fingerprint(bundled)["fingerprint"]
    assert report["query_ids"] == [q.id for q in bundled.queries]
    assert all(len(row["per_query"]["ndcg"]) == 20 for row in report["results"])
    assert all("recall_ci" in row and "ndcg_ci" in row for row in report["results"])
