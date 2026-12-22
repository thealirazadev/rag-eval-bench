"""Command line: ``ragbench run bench.yaml`` benchmarks; ``ragbench compare`` pairs two runs."""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from ragbench.bench import run, to_markdown
from ragbench.compare import METRICS, ReportError, compare, load_report
from ragbench.compare import to_markdown as comparison_markdown
from ragbench.config import load_config
from ragbench.data import DatasetError, load_dataset
from ragbench.report import build_report
from ragbench.retrievers import EmbeddingError


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ragbench", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run_cmd = sub.add_parser("run", help="run a benchmark config")
    run_cmd.add_argument("config", type=Path)
    run_cmd.add_argument("--json", type=Path, help="also write results to this JSON file")
    compare_cmd = sub.add_parser("compare", help="compare two --json reports of the same data")
    compare_cmd.add_argument("base", type=Path)
    compare_cmd.add_argument("new", type=Path)
    compare_cmd.add_argument("--metric", choices=list(METRICS), default="ndcg")
    compare_cmd.add_argument(
        "--fail-on-worse", action="store_true", help="exit 1 if any configuration got worse"
    )
    args = parser.parse_args(argv)
    if args.command == "compare":
        return _compare(args.base, args.new, args.metric, args.fail_on_worse)

    try:
        config = load_config(args.config)
        dataset = load_dataset(config.dataset)
        if args.json:
            # Checked before the run, which may take an hour of paid embedding calls, so a bad
            # path cannot throw the results away at the end.
            if args.json.is_dir():
                raise IsADirectoryError(f"--json {args.json} is a directory")
            args.json.parent.mkdir(parents=True, exist_ok=True)
        results = run(dataset, config.chunkers, config.retrievers, config.k)
    except (ValueError, DatasetError, EmbeddingError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(
        f"dataset: {dataset.name} ({len(dataset.documents)} documents, "
        f"{len(dataset.queries)} queries)\n"
    )
    print(to_markdown(results))
    if args.json:
        report = build_report(dataset, results)
        try:
            args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        except OSError as exc:
            print(f"error: could not write {args.json}: {exc}", file=sys.stderr)
            return 2
    return 0


def _compare(base: Path, new: Path, metric: str, fail_on_worse: bool) -> int:
    try:
        comparison = compare(load_report(base), load_report(new), metric)
    except ReportError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(comparison_markdown(comparison))
    worse = any(change.verdict == "worse" for change in comparison.changes)
    return 1 if fail_on_worse and worse else 0


if __name__ == "__main__":
    sys.exit(main())
