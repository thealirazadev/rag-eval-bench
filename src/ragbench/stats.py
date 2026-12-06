"""Bootstrap confidence intervals over per-query scores.

Small query sets make close configurations indistinguishable; resampling queries shows how much
of a gap is noise. Seeded, so a run reproduces exactly.
"""

import math
import random
from collections.abc import Sequence

RESAMPLES = 2000
SEED = 13


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _resampled_means(columns: Sequence[Sequence[float]], resamples: int, seed: int) -> list[float]:
    """Means of (first column minus second, or the single column) over resampled query indices."""
    rng = random.Random(seed)
    n = len(columns[0])
    means = []
    for _ in range(resamples):
        picks = [rng.randrange(n) for _ in range(n)]
        if len(columns) == 1:
            means.append(_mean([columns[0][i] for i in picks]))
        else:
            means.append(_mean([columns[0][i] - columns[1][i] for i in picks]))
    means.sort()
    return means


def _interval(means: list[float], level: float) -> tuple[float, float]:
    tail = (1 - level) / 2
    low = means[int(tail * (len(means) - 1))]
    high = means[int((1 - tail) * (len(means) - 1))]
    return low, high


def confidence_interval(
    scores: Sequence[float], level: float = 0.95, resamples: int = RESAMPLES, seed: int = SEED
) -> tuple[float, float]:
    if not scores:
        return 0.0, 0.0
    return _interval(_resampled_means([scores], resamples, seed), level)


def ties_with_best(
    columns: Sequence[Sequence[float]],
    level: float = 0.95,
    resamples: int = RESAMPLES,
    seed: int = SEED,
) -> list[bool]:
    """For each configuration, whether the queries cannot tell it apart from the best one.

    ``columns`` holds one list of per-query scores per configuration, all over the same queries.
    Comparing every configuration with the observed best at a 95% level each runs many tests at
    once, and picking the best from the same data favours it further, so with a handful of equal
    configurations some are usually flagged as worse by chance alone. This uses one simultaneous
    bound instead: each resample of the queries measures how far any pairwise gap moved from the
    observed gap (the largest minus the smallest shift of a configuration's mean), and a
    configuration is worse only when its gap to the best exceeds the ``level`` quantile of that
    movement. The chance of calling any equal configuration worse is then at most ``1 - level``,
    however many configurations there are and whichever one came out on top.
    """
    if not columns:
        return []
    n = len(columns[0])
    if any(len(column) != n for column in columns):
        raise ValueError("paired scores must cover the same queries")
    if n == 0:
        return [True] * len(columns)
    observed = [_mean(column) for column in columns]
    rng = random.Random(seed)
    spreads = []
    for _ in range(resamples):
        picks = [rng.randrange(n) for _ in range(n)]
        shifts = [
            _mean([column[i] for i in picks]) - mean
            for column, mean in zip(columns, observed, strict=True)
        ]
        spreads.append(max(shifts) - min(shifts))
    spreads.sort()
    bound = spreads[min(math.ceil(level * resamples), resamples) - 1]
    best = max(observed)
    # A small tolerance keeps exact ties (zero gap and zero bound up to rounding) as ties.
    return [best - mean <= bound + 1e-12 for mean in observed]


def paired_difference_interval(
    a: Sequence[float],
    b: Sequence[float],
    level: float = 0.95,
    resamples: int = RESAMPLES,
    seed: int = SEED,
) -> tuple[float, float]:
    """Interval for mean(a - b) over the same queries. Containing 0 means no clear difference."""
    if len(a) != len(b):
        raise ValueError("paired scores must cover the same queries")
    if not a:
        return 0.0, 0.0
    return _interval(_resampled_means([a, b], resamples, seed), level)


def simultaneous_change_bound(
    differences: Sequence[Sequence[float]],
    level: float = 0.95,
    resamples: int = RESAMPLES,
    seed: int = SEED,
) -> float:
    """Half-width of intervals that cover every configuration's mean change at once.

    ``differences`` holds one list of per-query changes (new minus base) per configuration, all
    over the same queries. Each resample measures the largest distance any configuration's mean
    change moved from its observed value; the ``level`` quantile of that distance is a bound that
    holds for all configurations together, so comparing many of them does not raise the chance
    of calling an unchanged one better or worse.
    """
    if not differences:
        return 0.0
    n = len(differences[0])
    if any(len(column) != n for column in differences):
        raise ValueError("paired scores must cover the same queries")
    if n == 0:
        return 0.0
    observed = [_mean(column) for column in differences]
    rng = random.Random(seed)
    widest = []
    for _ in range(resamples):
        picks = [rng.randrange(n) for _ in range(n)]
        widest.append(
            max(
                abs(_mean([column[i] for i in picks]) - mean)
                for column, mean in zip(differences, observed, strict=True)
            )
        )
    widest.sort()
    return widest[min(math.ceil(level * resamples), resamples) - 1]
