"""Benchmark configs: load a YAML file and validate all of it before anything runs.

A typo in the last retriever, or a malformed chunker, should fail in a second, not after an hour
of paid embedding calls for the configurations listed before it.
"""

from dataclasses import dataclass
from pathlib import Path

import yaml

from ragbench.bench import make_retriever
from ragbench.chunking import build_chunker

_KEYS = frozenset({"dataset", "k", "chunkers", "retrievers"})


class ConfigError(ValueError):
    """The config file is malformed; the message names the file and the offending entry."""


@dataclass(frozen=True)
class BenchConfig:
    dataset: Path
    k: int
    chunkers: tuple[dict[str, object], ...]
    retrievers: tuple[str, ...]


def load_config(path: Path) -> BenchConfig:
    """Read and validate a config. ``dataset`` is resolved relative to the config file."""
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path}: invalid YAML: {exc}") from exc
    return parse_config(raw if raw is not None else {}, path)


def parse_config(raw: object, path: Path) -> BenchConfig:
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: expected a mapping")
    for key in ("dataset", "chunkers", "retrievers"):
        if key not in raw:
            raise ConfigError(f"{path}: missing '{key}'")
    unknown = set(raw) - _KEYS
    if unknown:
        raise ConfigError(f"{path}: unknown keys {sorted(map(str, unknown))}")

    dataset = raw["dataset"]
    if not isinstance(dataset, str) or not dataset.strip():
        raise ConfigError(f"{path}: 'dataset' must be a path")

    k = raw.get("k", 5)
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ConfigError(f"{path}: 'k' must be a positive integer, got {k!r}")

    return BenchConfig(
        dataset=(path.parent / dataset).resolve(),
        k=k,
        chunkers=_chunkers(raw["chunkers"], path),
        retrievers=_retrievers(raw["retrievers"], path),
    )


def _chunkers(value: object, path: Path) -> tuple[dict[str, object], ...]:
    if not isinstance(value, list) or not value:
        raise ConfigError(f"{path}: 'chunkers' must be a non-empty list")
    specs: list[dict[str, object]] = []
    labels: set[str] = set()
    for i, spec in enumerate(value):
        where = f"{path}: chunkers[{i}]"
        if not isinstance(spec, dict):
            raise ConfigError(f"{where}: expected a mapping like {{type: paragraph}}, got {spec!r}")
        try:
            build_chunker(spec)
        except ValueError as exc:
            raise ConfigError(f"{where}: {exc}") from exc
        label = str(spec.get("name") or spec.get("type", "document"))
        if label in labels:
            raise ConfigError(f"{where}: duplicate chunker name {label!r}; give each a 'name'")
        labels.add(label)
        specs.append(spec)
    return tuple(specs)


def _retrievers(value: object, path: Path) -> tuple[str, ...]:
    if not isinstance(value, list) or not value:
        raise ConfigError(f"{path}: 'retrievers' must be a non-empty list, e.g. [bm25]")
    specs: list[str] = []
    for i, spec in enumerate(value):
        where = f"{path}: retrievers[{i}]"
        if not isinstance(spec, str):
            raise ConfigError(f"{where}: expected a string like 'bm25', got {spec!r}")
        if spec in specs:
            raise ConfigError(f"{where}: duplicate retriever {spec!r}")
        try:
            # Building is cheap and makes no network call; it checks the spec and API keys.
            make_retriever(spec)()
        except ValueError as exc:
            raise ConfigError(f"{where}: {exc}") from exc
        specs.append(spec)
    return tuple(specs)
