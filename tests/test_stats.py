import random

import pytest

from ragbench.bench import Result, _mark_ties, run, to_markdown
from ragbench.data import Dataset, Document, Query
from ragbench.stats import (
    confidence_interval,
    paired_difference_interval,
    simultaneous_change_bound,
    ties_with_best,
)


def test_interval_brackets_the_mean_and_is_reproducible() -> None:
    scores = [1.0, 0.0, 1.0, 1.0, 0.5, 0.0, 1.0, 1.0]
    low, high = confidence_interval(scores)

    assert low <= sum(scores) / len(scores) <= high
    assert confidence_interval(scores) == (low, high)
    assert confidence_interval([0.7] * 10) == pytest.approx((0.7, 0.7))
    assert confidence_interval([]) == (0.0, 0.0)


def test_paired_difference_separates_a_clear_gap_and_not_noise() -> None:
    better, worse = [1.0] * 30, [0.0] * 30
    low, _ = paired_difference_interval(better, worse)
    assert low > 0

    noisy_a = [1.0, 0.0] * 15
    noisy_b = [0.0, 1.0] * 15
    low, high = paired_difference_interval(noisy_a, noisy_b)
    assert low <= 0 <= high

    with pytest.raises(ValueError):
        paired_difference_interval([1.0], [1.0, 0.0])
    assert paired_difference_interval([], []) == (0.0, 0.0)


def result(name: str, scores: list[float]) -> Result:
    mean = sum(scores) / len(scores)
    return Result("doc", name, 1, mean, mean, mean, 0.1, 1, per_query_ndcg=tuple(scores))


def test_the_report_marks_a_clearly_worse_configuration() -> None:
    best = result("best", [1.0] * 30)
    close = result("close", [1.0] * 29 + [0.0])
    worse = result("worse", [1.0, 0.0] * 15)
    marked = {r.retriever: r for r in _mark_ties([close, best, worse])}

    assert marked["best"].ties_best and marked["close"].ties_best
    assert not marked["worse"].ties_best
    assert "per_query_ndcg" not in marked["best"].as_dict()
    assert "| worse |" in to_markdown(list(marked.values()))
    assert _mark_ties([]) == []


def test_run_reports_intervals_for_every_configuration() -> None:
    docs = tuple(Document(f"d{i}", "", f"code{i}x{i}z alpha") for i in range(10))
    queries = tuple(Query(f"q{i}", f"code{i}x{i}z", frozenset({f"d{i}"})) for i in range(10))
    results = run(
        Dataset("synthetic", docs, queries),
        [{"name": "doc", "type": "document"}],
        ["bm25", "dense:trigram"],
        k=1,
    )

    assert all(r.as_dict()["ndcg_ci"] == [1.0, 1.0] for r in results)


def test_a_lower_level_gives_a_narrower_interval_inside_the_wider_one() -> None:
    scores = [1.0, 0.0, 1.0, 1.0, 0.5, 0.0, 1.0, 1.0, 0.25, 0.75]
    wide_low, wide_high = confidence_interval(scores, level=0.95)
    narrow_low, narrow_high = confidence_interval(scores, level=0.5)

    assert wide_low <= narrow_low <= narrow_high <= wide_high
    assert narrow_high - narrow_low < wide_high - wide_low


def equal_configurations(seed: int, configs: int = 9, queries: int = 40) -> list[list[float]]:
    """Per-query scores for configurations that are all equally good in expectation."""
    rng = random.Random(seed)
    difficulty = [rng.random() for _ in range(queries)]
    return [
        [min(1.0, max(0.0, d + rng.gauss(0, 0.25))) for d in difficulty] for _ in range(configs)
    ]


def flagged_by_pairwise_intervals(columns: list[list[float]]) -> int:
    """How many configurations a separate 95% interval against the best would call worse."""
    best = max(columns, key=sum)
    worse = 0
    for column in columns:
        low, high = paired_difference_interval(best, column, resamples=500)
        worse += not low <= 0 <= high
    return worse


def test_equal_configurations_are_not_called_worse_by_chance() -> None:
    trials = [equal_configurations(seed) for seed in range(30)]

    # Separate intervals against the observed best call some equal configuration worse in
    # most runs; the simultaneous bound keeps that to about one run in twenty.
    pairwise_false = sum(flagged_by_pairwise_intervals(columns) > 0 for columns in trials)
    joint_false = sum(not all(ties_with_best(columns, resamples=500)) for columns in trials)
    assert pairwise_false >= 10
    assert joint_false <= 3


def test_a_clearly_worse_configuration_is_still_flagged_among_many() -> None:
    columns = equal_configurations(seed=7, configs=6)
    columns.append([max(0.0, score - 0.5) for score in columns[0]])

    ties = ties_with_best(columns)
    assert ties[:6] == [True] * 6
    assert ties[6] is False


def test_ties_with_best_edge_cases() -> None:
    assert ties_with_best([]) == []
    assert ties_with_best([[0.2, 0.4]]) == [True]
    assert ties_with_best([[], []]) == [True, True]
    assert ties_with_best([[1.0, 0.0], [1.0, 0.0]]) == [True, True]
    assert ties_with_best([[1.0] * 30, [0.0] * 30]) == [True, False]
    with pytest.raises(ValueError):
        ties_with_best([[1.0], [1.0, 0.0]])


def test_simultaneous_change_bound_covers_real_changes_and_not_noise() -> None:
    rng = random.Random(1)
    noise = [[rng.uniform(-0.2, 0.2) for _ in range(200)] for _ in range(8)]
    shifted = [value + 0.3 for value in noise[0]]

    bound = simultaneous_change_bound([*noise, shifted])

    assert 0 < bound < 0.1
    assert all(abs(sum(column) / 200) <= bound for column in noise)
    assert sum(shifted) / 200 - bound > 0


def test_simultaneous_change_bound_widens_with_more_configurations() -> None:
    rng = random.Random(2)
    columns = [[rng.uniform(-1, 1) for _ in range(50)] for _ in range(5)]

    widths = [simultaneous_change_bound(columns[:count]) for count in range(1, 6)]

    assert widths == sorted(widths) and widths[-1] > widths[0]


def test_simultaneous_change_bound_edges() -> None:
    assert simultaneous_change_bound([]) == 0.0
    assert simultaneous_change_bound([[], []]) == 0.0
    assert simultaneous_change_bound([[0.0, 0.0]]) == 0.0
    with pytest.raises(ValueError):
        simultaneous_change_bound([[1.0], [1.0, 0.0]])
