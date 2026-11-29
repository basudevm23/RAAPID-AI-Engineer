from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


DEFAULT_CHUNK_WORDS = 400
DEFAULT_OVERLAP_WORDS = 50


@dataclass(frozen=True)
class CorpusChunk:
    chunk_id: str
    document_id: str
    document_title: str
    document_type: str
    chunk_index: int
    text: str
    source_file: str = ""

    def as_dict(self) -> dict[str, object]:
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "document_title": self.document_title,
            "document_type": self.document_type,
            "chunk_index": self.chunk_index,
            "text": self.text,
            "source_file": self.source_file,
        }


def split_into_words(text: str) -> list[str]:
    return text.split()


def chunk_document(
    text: str,
    *,
    document_id: str,
    document_title: str,
    document_type: str,
    source_file: str = "",
    chunk_words: int = DEFAULT_CHUNK_WORDS,
    overlap_words: int = DEFAULT_OVERLAP_WORDS,
) -> list[CorpusChunk]:
    if chunk_words <= 0:
        raise ValueError("chunk_words must be positive")
    if overlap_words < 0 or overlap_words >= chunk_words:
        raise ValueError("overlap_words must be non-negative and smaller than chunk_words")

    words = split_into_words(text)
    if not words:
        return []

    chunks: list[CorpusChunk] = []
    start = 0
    chunk_index = 1
    while start < len(words):
        end = min(start + chunk_words, len(words))
        chunk_text = " ".join(words[start:end])
        chunk_id = f"{document_id}:chunk-{chunk_index:03d}"
        chunks.append(
            CorpusChunk(
                chunk_id=chunk_id,
                document_id=document_id,
                document_title=document_title,
                document_type=document_type,
                chunk_index=chunk_index,
                text=chunk_text,
                source_file=source_file,
            )
        )
        if end == len(words):
            break
        start = end - overlap_words
        chunk_index += 1
    return chunks


def load_corpus(base_dir: str | Path) -> list[CorpusChunk]:
    base_path = Path(base_dir)
    manifest_path = base_path / "corpus_manifest.json"
    corpus_dir = base_path / "corpus"

    with manifest_path.open("r", encoding="utf-8") as manifest_file:
        manifest = json.load(manifest_file)

    chunks: list[CorpusChunk] = []
    for document in manifest:
        source_path = corpus_dir / document["source_file"]
        text = source_path.read_text(encoding="utf-8")
        chunks.extend(
            chunk_document(
                text,
                document_id=document["document_id"],
                document_title=document["title"],
                document_type=document["document_type"],
                source_file=document["source_file"],
            )
        )
    return chunks


def load_eval_queries(base_dir: str | Path) -> list[dict[str, object]]:
    eval_path = Path(base_dir) / "eval_queries.json"
    with eval_path.open("r", encoding="utf-8") as eval_file:
        queries = json.load(eval_file)
    if not isinstance(queries, list):
        raise ValueError("eval_queries.json must contain a JSON list")
    return queries


def iter_chunk_text(chunks: Iterable[CorpusChunk]) -> Iterable[str]:
    for chunk in chunks:
        yield chunk.text
