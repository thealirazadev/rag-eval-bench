"""Chunking strategies. Each turns documents into chunks that remember their source document."""

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from ragbench.data import Document


@dataclass(frozen=True)
class Chunk:
    id: str
    doc_id: str
    text: str


Chunker = Callable[[Iterable[Document]], list[Chunk]]


def whole_document() -> Chunker:
    def chunk(documents: Iterable[Document]) -> list[Chunk]:
        return [Chunk(f"{d.id}#0", d.id, f"{d.title}\n{d.text}".strip()) for d in documents]

    return chunk


def fixed_words(size: int, overlap: int = 0) -> Chunker:
    """Windows of ``size`` words, each starting ``size - overlap`` words after the previous one."""
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("need size > 0 and 0 <= overlap < size")
    step = size - overlap

    def chunk(documents: Iterable[Document]) -> list[Chunk]:
        chunks = []
        for doc in documents:
            words = doc.text.split()
            for n, start in enumerate(range(0, max(len(words) - overlap, 1), step)):
                piece = " ".join(words[start : start + size])
                chunks.append(Chunk(f"{doc.id}#{n}", doc.id, f"{doc.title}\n{piece}".strip()))
        return chunks

    return chunk


def paragraphs(max_words: int = 200) -> Chunker:
    """One chunk per paragraph, merging short neighbours up to ``max_words``.

    A paragraph longer than ``max_words`` is cut into consecutive windows of ``max_words``
    words, so no chunk goes over the limit; its last window packs with the paragraphs after
    it like any short paragraph.
    """

    def chunk(documents: Iterable[Document]) -> list[Chunk]:
        chunks: list[Chunk] = []
        for doc in documents:
            groups: list[list[str]] = []
            current: list[str] = []
            for para in (p.strip() for p in re.split(r"\n\s*\n", doc.text)):
                if not para:
                    continue
                if current and len(" ".join([*current, para]).split()) > max_words:
                    groups.append(current)
                    current = []
                words = para.split()
                if len(words) > max_words:
                    while len(words) > max_words:
                        groups.append([" ".join(words[:max_words])])
                        words = words[max_words:]
                    para = " ".join(words)
                current.append(para)
            if current:
                groups.append(current)
            chunks.extend(
                Chunk(f"{doc.id}#{n}", doc.id, f"{doc.title}\n" + "\n\n".join(group))
                for n, group in enumerate(groups)
            )
        return chunks

    return chunk


_SETTINGS: dict[str, dict[str, int]] = {
    "document": {},
    "fixed": {"size": 100, "overlap": 0},
    "paragraph": {"max_words": 200},
}


def _int_setting(spec: dict[str, object], kind: str, key: str) -> int:
    value = spec.get(key, _SETTINGS[kind][key])
    # bool is an int subclass; "size: yes" is a typo, not 1.
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{kind} chunker: {key!r} must be an integer, got {value!r}")
    return value


def build_chunker(spec: dict[str, object]) -> Chunker:
    """Build a chunker from a config entry, rejecting unknown types, keys, and non-integers."""
    kind = spec.get("type", "document")
    if not isinstance(kind, str) or kind not in _SETTINGS:
        raise ValueError(f"unknown chunker type {kind!r}")
    unknown = set(spec) - {"name", "type", *_SETTINGS[kind]}
    if unknown:
        raise ValueError(f"{kind} chunker: unknown settings {sorted(unknown)}")
    if kind == "fixed":
        return fixed_words(_int_setting(spec, kind, "size"), _int_setting(spec, kind, "overlap"))
    if kind == "paragraph":
        max_words = _int_setting(spec, kind, "max_words")
        if max_words <= 0:
            raise ValueError("paragraph chunker: 'max_words' must be positive")
        return paragraphs(max_words)
    return whole_document()
