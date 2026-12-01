"""Benchmark datasets: documents plus queries labeled with their relevant document ids."""

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    text: str


@dataclass(frozen=True)
class Query:
    id: str
    text: str
    relevant: frozenset[str]


@dataclass(frozen=True)
class Dataset:
    name: str
    documents: tuple[Document, ...]
    queries: tuple[Query, ...]


class DatasetError(Exception):
    pass


Row = tuple[str, dict[str, object]]  # ("path:line", parsed object)


def _read_jsonl(path: Path) -> list[Row]:
    """Parsed JSON objects with their "path:line" location for error messages."""
    if not path.exists():
        raise DatasetError(f"missing {path}")
    rows: list[Row] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        where = f"{path}:{number}"
        try:
            row = json.loads(line)
        except ValueError as exc:
            raise DatasetError(f"{where}: invalid JSON") from exc
        if not isinstance(row, dict):
            raise DatasetError(f"{where}: expected a JSON object")
        rows.append((where, row))
    return rows


def _id(where: str, row: dict[str, object], key: str) -> str:
    value = row.get(key)
    # Numeric ids are common in exported data; they are compared as strings.
    if isinstance(value, bool) or not isinstance(value, str | int) or value == "":
        raise DatasetError(f"{where}: '{key}' must be a non-empty string")
    return str(value)


def _text(where: str, row: dict[str, object], key: str, required: bool = True) -> str:
    value = row.get(key)
    if value is None and not required:
        return ""
    if not isinstance(value, str):
        raise DatasetError(f"{where}: '{key}' must be a string")
    return value


def _documents(rows: list[Row], id_key: str) -> tuple[Document, ...]:
    documents: dict[str, Document] = {}
    for where, row in rows:
        doc_id = _id(where, row, id_key)
        if doc_id in documents:
            raise DatasetError(f"{where}: duplicate document id {doc_id!r}")
        documents[doc_id] = Document(
            id=doc_id,
            title=_text(where, row, "title", required=False),
            text=_text(where, row, "text"),
        )
    return tuple(documents.values())


def _check_unique_queries(queries: tuple[Query, ...], path: Path) -> None:
    seen: set[str] = set()
    for query in queries:
        if query.id in seen:
            raise DatasetError(f"{path}: duplicate query id {query.id!r}")
        seen.add(query.id)


def load_beir(directory: Path, split: str = "test") -> Dataset:
    """Load a BEIR-format dataset: corpus.jsonl, queries.jsonl, and qrels/<split>.tsv.

    Relevance grades above 0 count as relevant (metrics here are binary). Queries without a
    relevant document in the split are dropped, as BEIR's own evaluation does.
    """
    qrels_path = directory / "qrels" / f"{split}.tsv"
    if not qrels_path.exists():
        raise DatasetError(f"missing {qrels_path}")
    documents = _documents(_read_jsonl(directory / "corpus.jsonl"), "_id")
    known = {doc.id for doc in documents}
    relevant: dict[str, set[str]] = {}
    for number, line in enumerate(qrels_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split("\t")
        if number == 1 and fields[0] == "query-id":
            continue
        if len(fields) != 3:
            raise DatasetError(f"{qrels_path}:{number}: expected query-id, corpus-id, score")
        query_id, doc_id, score = fields
        try:
            graded = int(score) > 0
        except ValueError as exc:
            raise DatasetError(f"{qrels_path}:{number}: score must be an integer") from exc
        if doc_id not in known:
            raise DatasetError(f"{qrels_path}:{number}: unknown document id {doc_id!r}")
        if graded:
            relevant.setdefault(query_id, set()).add(doc_id)
    queries_path = directory / "queries.jsonl"
    queries = []
    for where, row in _read_jsonl(queries_path):
        query_id = _id(where, row, "_id")
        if query_id in relevant:
            queries.append(
                Query(
                    id=query_id,
                    text=_text(where, row, "text"),
                    relevant=frozenset(relevant[query_id]),
                )
            )
    if not queries:
        raise DatasetError(f"{qrels_path}: no query has a relevant document")
    _check_unique_queries(tuple(queries), queries_path)
    return Dataset(name=directory.name, documents=documents, queries=tuple(queries))


def load_dataset(directory: Path) -> Dataset:
    """Load ``documents.jsonl`` and ``queries.jsonl`` from a directory and validate the labels.

    A directory holding ``corpus.jsonl`` is read as a BEIR dataset instead (test split).
    """
    if (directory / "corpus.jsonl").exists():
        return load_beir(directory)
    documents = _documents(_read_jsonl(directory / "documents.jsonl"), "id")
    known = {doc.id for doc in documents}
    queries_path = directory / "queries.jsonl"
    queries = []
    for where, row in _read_jsonl(queries_path):
        query_id = _id(where, row, "id")
        relevant = row.get("relevant")
        if not isinstance(relevant, list) or not relevant:
            raise DatasetError(f"{where}: query {query_id}: 'relevant' must be a non-empty list")
        if any(isinstance(r, bool) or not isinstance(r, str | int) for r in relevant):
            raise DatasetError(f"{where}: query {query_id}: 'relevant' must list document ids")
        labels = frozenset(map(str, relevant))
        unknown = labels - known
        if unknown:
            raise DatasetError(f"{where}: query {query_id}: unknown document ids {sorted(unknown)}")
        queries.append(Query(id=query_id, text=_text(where, row, "text"), relevant=labels))
    _check_unique_queries(tuple(queries), queries_path)
    return Dataset(name=directory.name, documents=documents, queries=tuple(queries))
