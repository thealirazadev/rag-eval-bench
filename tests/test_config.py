from pathlib import Path

import pytest

from ragbench.chunking import build_chunker
from ragbench.cli import main
from ragbench.config import ConfigError, load_config, parse_config

ROOT = Path(__file__).parents[1]
HELP_CENTER = str(ROOT / "data" / "help-center")
CONFIG = Path("bench.yaml")


def config(**overrides: object) -> dict[str, object]:
    raw: dict[str, object] = {
        "dataset": HELP_CENTER,
        "chunkers": [{"type": "document"}],
        "retrievers": ["bm25"],
    }
    raw.update(overrides)
    return raw


def test_a_valid_config_is_typed_and_resolved(tmp_path: Path) -> None:
    path = tmp_path / "bench.yaml"
    path.write_text("dataset: data\nk: 3\nchunkers: [{type: document}]\nretrievers: [bm25]\n")

    loaded = load_config(path)

    assert loaded.dataset == (tmp_path / "data").resolve()
    assert loaded.k == 3
    assert loaded.chunkers == ({"type": "document"},)
    assert loaded.retrievers == ("bm25",)
    assert parse_config(config(), CONFIG).k == 5


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"k": 0}, "'k' must be a positive integer"),
        ({"k": -2}, "'k' must be a positive integer"),
        ({"k": "3"}, "'k' must be a positive integer"),
        ({"k": True}, "'k' must be a positive integer"),
        ({"retriever": ["bm25"]}, r"unknown keys \['retriever'\]"),
        ({"dataset": 7}, "'dataset' must be a path"),
        ({"retrievers": "bm25"}, "'retrievers' must be a non-empty list"),
        ({"retrievers": []}, "'retrievers' must be a non-empty list"),
        ({"retrievers": [{"bm25": 1}]}, r"retrievers\[0\]: expected a string"),
        ({"retrievers": ["bm25", "bm25"]}, r"retrievers\[1\]: duplicate retriever"),
        ({"retrievers": ["bm25", "sparse"]}, r"retrievers\[1\]: unknown retriever 'sparse'"),
        ({"retrievers": ["dense:nope"]}, "unknown embedder 'nope'"),
        ({"chunkers": {"type": "document"}}, "'chunkers' must be a non-empty list"),
        ({"chunkers": ["document"]}, r"chunkers\[0\]: expected a mapping"),
        ({"chunkers": [{"type": "fixed", "size": "big"}]}, "'size' must be an integer"),
        (
            {"chunkers": [{"type": "document"}, {"type": "document"}]},
            r"chunkers\[1\]: duplicate chunker name 'document'",
        ),
    ],
)
def test_bad_configs_name_the_problem(overrides: dict[str, object], message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        parse_config(config(**overrides), CONFIG)


def test_missing_voyage_key_fails_before_anything_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VOYAGE_API_KEY", raising=False)
    with pytest.raises(ConfigError, match=r"retrievers\[1\]: VOYAGE_API_KEY is required"):
        parse_config(config(retrievers=["bm25", "hybrid:voyage"]), CONFIG)


@pytest.mark.parametrize(
    ("text", "message"),
    [("[1, 2]\n", "expected a mapping"), ("a: [\n", "invalid YAML"), ("", "missing 'dataset'")],
)
def test_unreadable_config_files_are_config_errors(tmp_path: Path, text: str, message: str) -> None:
    path = tmp_path / "bench.yaml"
    path.write_text(text)
    with pytest.raises(ConfigError, match=message):
        load_config(path)


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        ({"type": "fixed", "size": 1.5}, "'size' must be an integer"),
        ({"type": "fixed", "size": True}, "'size' must be an integer"),
        ({"type": "fixed", "overlpa": 5}, r"unknown settings \['overlpa'\]"),
        ({"type": "paragraph", "max_words": 0}, "'max_words' must be positive"),
        ({"type": "document", "size": 5}, r"unknown settings \['size'\]"),
        ({"type": ["fixed"]}, "unknown chunker type"),
    ],
)
def test_chunker_settings_are_strict(spec: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        build_chunker(spec)


def test_chunker_defaults_still_apply() -> None:
    chunker = build_chunker({"name": "f", "type": "fixed", "overlap": 10})
    assert callable(chunker)


def test_the_cli_reports_dataset_and_config_errors_without_a_traceback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "documents.jsonl").write_text('{"id": "a", "text": "x"}\n{"text": "y"}\n')
    (tmp_path / "d" / "queries.jsonl").write_text('{"id": "q", "text": "x", "relevant": ["a"]}\n')
    (tmp_path / "data.yaml").write_text(
        "dataset: d\nchunkers: [{type: document}]\nretrievers: [bm25]\n"
    )
    (tmp_path / "config.yaml").write_text(
        f"dataset: {HELP_CENTER}\nk: -2\nchunkers: [{{type: document}}]\nretrievers: [bm25]\n"
    )

    assert main(["run", str(tmp_path / "data.yaml")]) == 2
    assert "documents.jsonl:2: 'id' must be a non-empty string" in capsys.readouterr().err
    assert main(["run", str(tmp_path / "config.yaml")]) == 2
    assert "'k' must be a positive integer" in capsys.readouterr().err
