"""Command line: ``ragbench run bench.yaml`` prints a results table and can write JSON."""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from ragbench.bench import run, to_markdown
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
    args = parser.parse_args(argv)

    try:
        config = load_config(args.config)
        dataset = load_dataset(config.dataset)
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
        args.json.parent.mkdir(parents=True, exist_ok=True)
        report = build_report(dataset, results)
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
