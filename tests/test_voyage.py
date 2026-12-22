import email.utils
import json
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import httpx
import pytest

from ragbench.bench import make_embedder
from ragbench.cli import main
from ragbench.retrievers import EmbeddingError, VoyageEmbedder, _parse_retry_after

ROOT = Path(__file__).parents[1]


Handler = Callable[[httpx.Request], httpx.Response]


def voyage(handler: Handler, sleeps: list[float] | None = None) -> VoyageEmbedder:
    embedder = VoyageEmbedder("vk", "voyage-3.5")
    embedder._client = httpx.Client(transport=httpx.MockTransport(handler))
    recorded = sleeps if sleeps is not None else []
    embedder._sleep = lambda seconds: recorded.append(float(seconds))
    return embedder


def ok(texts: int) -> httpx.Response:
    return httpx.Response(
        200, json={"data": [{"index": i, "embedding": [float(i)]} for i in range(texts)]}
    )


def sequence(*responses: httpx.Response | Exception) -> Handler:
    """A handler that answers with each response in turn (raising exceptions)."""
    pending: Iterator[httpx.Response | Exception] = iter(responses)

    def handler(request: httpx.Request) -> httpx.Response:
        item = next(pending)
        if isinstance(item, Exception):
            raise item
        return item

    return handler


def test_voyage_batches_and_restores_order() -> None:
    sizes: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        sizes.append(len(body["input"]))
        assert body["input_type"] == "query"
        data = [{"index": i, "embedding": [float(i)]} for i in range(len(body["input"]))]
        return httpx.Response(200, json={"data": data[::-1]})

    vectors = voyage(handler).embed(["t"] * 130, "query")

    assert sizes == [128, 2]
    assert vectors[:2] == [[0.0], [1.0]]


@pytest.mark.parametrize(
    ("handler", "message"),
    [
        (lambda r: httpx.Response(401, json={}), "check VOYAGE_API_KEY"),
        (lambda r: httpx.Response(500, json={}), "HTTP 500 after 6 attempts"),
        (
            lambda r: (_ for _ in ()).throw(httpx.ConnectError("down")),
            "unreachable after 6 attempts",
        ),
        (lambda r: httpx.Response(200, json={"error": "x"}), "without a 'data' list"),
        (lambda r: httpx.Response(200, json={"data": {}}), "without a 'data' list"),
        (lambda r: httpx.Response(200, text="<html>"), "without a 'data' list"),
        (lambda r: httpx.Response(200, json={"data": [{"index": 0}]}), "malformed"),
        (lambda r: httpx.Response(200, json={"data": ["v"]}), "malformed"),
        (lambda r: httpx.Response(200, json={"data": []}), "0 embeddings for 1 texts"),
    ],
)
def test_voyage_failures_are_clear_errors(handler: Handler, message: str) -> None:
    with pytest.raises(EmbeddingError, match=message):
        voyage(handler).embed(["t"], "document")


def test_rate_limits_and_server_errors_are_retried_with_growing_backoff() -> None:
    sleeps: list[float] = []
    embedder = voyage(
        sequence(
            httpx.Response(429),
            httpx.Response(503),
            httpx.ReadTimeout("slow"),
            httpx.Response(502),
            ok(2),
        ),
        sleeps,
    )

    assert embedder.embed(["a", "b"], "document") == [[0.0], [1.0]]
    # Jittered between half and all of 1, 2, 4, 8 seconds.
    assert len(sleeps) == 4
    for attempt, slept in enumerate(sleeps):
        assert 2**attempt / 2 <= slept <= 2**attempt


def test_backoff_is_capped() -> None:
    embedder = VoyageEmbedder("vk", max_backoff=3.0)
    assert all(embedder._delay(10, None) <= 3.0 for _ in range(50))


def test_retry_after_is_honoured_in_seconds_or_as_a_date() -> None:
    later = email.utils.formatdate(time.time() + 30, usegmt=True)
    sleeps: list[float] = []
    embedder = voyage(
        sequence(
            httpx.Response(429, headers={"Retry-After": "7"}),
            httpx.Response(429, headers={"Retry-After": later}),
            httpx.Response(429, headers={"Retry-After": "86400"}),
            httpx.Response(429, headers={"Retry-After": "soon"}),
            ok(1),
        ),
        sleeps,
    )

    embedder.embed(["a"], "query")

    assert sleeps[0] == 7.0
    assert 25 <= sleeps[1] <= 30
    assert sleeps[2] == VoyageEmbedder.max_retry_after
    assert 4 <= sleeps[3] <= 8  # unparseable hint: fall back to backoff for attempt 3


def test_client_errors_fail_at_once_with_the_api_detail() -> None:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(400, json={"detail": "batch has too many tokens"})

    with pytest.raises(EmbeddingError, match="HTTP 400: batch has too many tokens"):
        voyage(handler).embed(["a"], "document")
    assert calls == [1]


def test_no_retries_when_disabled() -> None:
    embedder = voyage(sequence(httpx.Response(429), ok(1)))
    embedder.max_retries = 0

    with pytest.raises(EmbeddingError, match=r"HTTP 429 after 1 attempt$"):
        embedder.embed(["a"], "document")


def test_voyage_needs_a_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VOYAGE_API_KEY", raising=False)
    with pytest.raises(ValueError, match="VOYAGE_API_KEY"):
        make_embedder("voyage")
    monkeypatch.setenv("VOYAGE_API_KEY", "vk")
    assert make_embedder("voyage:voyage-3-lite").name == "voyage:voyage-3-lite"
    with pytest.raises(ValueError, match="unknown embedder"):
        make_embedder("nope")


@pytest.mark.parametrize("name", ["voyage-3-large", "voyage:", "voyagex:voyage-3.5"])
def test_a_misspelled_voyage_embedder_is_refused_not_run_as_the_default(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # "dense:voyage-3-large" used to run voyage-3.5 under a label naming another model.
    monkeypatch.setenv("VOYAGE_API_KEY", "vk")
    with pytest.raises(ValueError, match="unknown embedder"):
        make_embedder(name)


def test_the_cli_reports_an_embedding_failure_without_a_traceback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def failing(self, texts, kind):  # type: ignore[no-untyped-def]
        raise EmbeddingError("Voyage API returned HTTP 401 (check VOYAGE_API_KEY)")

    monkeypatch.setenv("VOYAGE_API_KEY", "bad")
    monkeypatch.setattr(VoyageEmbedder, "embed", failing)
    config = tmp_path / "bench.yaml"
    config.write_text(
        f"dataset: {ROOT / 'data/help-center'}\nchunkers: [{{name: d, type: document}}]\n"
        "retrievers: [dense:voyage]\n"
    )

    assert main(["run", str(config)]) == 2
    assert "check VOYAGE_API_KEY" in capsys.readouterr().err


def test_retry_after_dates_without_a_zone_are_read_as_utc() -> None:
    # RFC 2822 "-0000" means "no zone information"; the parsed date is naive.
    assert _parse_retry_after("Mon, 01 Jan 2001 00:00:00 -0000") == 0.0
    assert _parse_retry_after("-3") == 0.0
    assert _parse_retry_after(None) is None


def test_voyage_cuts_batches_at_the_character_limit_too() -> None:
    sizes: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sizes.append(len(json.loads(request.content)["input"]))
        return ok(sizes[-1])

    embedder = voyage(handler)
    long = "x" * (embedder.max_batch_chars // 2)
    huge = "y" * (embedder.max_batch_chars * 2)

    vectors = embedder.embed([long, long, long, huge, "short", "short"], "document")

    # Two halves fill a batch; a text over the limit goes alone; short texts share a batch.
    assert sizes == [2, 1, 1, 2]
    assert len(vectors) == 6
