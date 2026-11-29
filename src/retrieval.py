from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Iterable, Protocol, Sequence

from src.corpus import CorpusChunk


TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
STOP_WORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "can",
    "do",
    "does",
    "for",
    "from",
    "has",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "the",
    "to",
    "was",
    "what",
    "when",
    "where",
    "which",
    "with",
}


def tokenize(text: str) -> list[str]:
    return [token for token in TOKEN_PATTERN.findall(text.lower()) if token not in STOP_WORDS]


class EmbeddingProvider(Protocol):
    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        ...


class OptionalLocalEmbeddingProvider:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model = None

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError(
                    "Local embeddings require the optional sentence-transformers package"
                ) from exc
            self._model = SentenceTransformer(self.model_name)
        vectors = self._model.encode(list(texts), normalize_embeddings=True)
        return [vector.tolist() for vector in vectors]


@dataclass(frozen=True)
class RetrievalResult:
    chunk: CorpusChunk
    score: float
    lexical_score: float
    embedding_score: float | None

    def as_dict(self) -> dict[str, object]:
        result = self.chunk.as_dict()
        result.update(
            {
                "retrieval_score": round(self.score, 6),
                "lexical_score": round(self.lexical_score, 6),
                "embedding_score": (
                    None
                    if self.embedding_score is None
                    else round(self.embedding_score, 6)
                ),
            }
        )
        return result


class HybridRetriever:
    def __init__(
        self,
        chunks: Iterable[CorpusChunk],
        *,
        relevance_threshold: float = 0.12,
        lexical_weight: float = 0.75,
        embedding_weight: float = 0.25,
        embedding_provider: EmbeddingProvider | None = None,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if relevance_threshold < 0.0 or relevance_threshold > 1.0:
            raise ValueError("relevance_threshold must be between 0 and 1")
        if lexical_weight < 0.0 or embedding_weight < 0.0:
            raise ValueError("retrieval weights must be non-negative")
        if lexical_weight + embedding_weight <= 0.0:
            raise ValueError("at least one retrieval weight must be positive")

        self.chunks = list(chunks)
        if not self.chunks:
            raise ValueError("retriever requires at least one corpus chunk")

        self.relevance_threshold = relevance_threshold
        self.lexical_weight = lexical_weight
        self.embedding_weight = embedding_weight
        self.embedding_provider = embedding_provider
        self.k1 = k1
        self.b = b

        self._document_ids = [chunk.chunk_id for chunk in self.chunks]
        self._tokenized = [tokenize(chunk.text) for chunk in self.chunks]
        self._lengths = [len(tokens) for tokens in self._tokenized]
        self._average_length = sum(self._lengths) / len(self._lengths)
        self._document_frequencies = Counter()
        for tokens in self._tokenized:
            self._document_frequencies.update(set(tokens))
        self._chunk_embeddings = self._build_embeddings()

    def _build_embeddings(self) -> list[list[float]] | None:
        if self.embedding_provider is None:
            return None
        texts = [chunk.text for chunk in self.chunks]
        return self.embedding_provider.embed(texts)

    def _inverse_document_frequency(self, term: str) -> float:
        frequency = self._document_frequencies[term]
        document_count = len(self.chunks)
        return math.log(1.0 + ((document_count - frequency + 0.5) / (frequency + 0.5)))

    def _bm25_score(self, query_tokens: Sequence[str], document_index: int) -> float:
        frequencies = Counter(self._tokenized[document_index])
        document_length = self._lengths[document_index]
        length_normalization = 1.0 - self.b
        length_normalization += self.b * (document_length / self._average_length)

        score = 0.0
        for term in set(query_tokens):
            frequency = frequencies[term]
            if frequency == 0:
                continue
            inverse_document_frequency = self._inverse_document_frequency(term)
            numerator = frequency * (self.k1 + 1.0)
            denominator = frequency + self.k1 * length_normalization
            score += inverse_document_frequency * (numerator / denominator)
        return score

    def _cosine_similarity(
        self,
        first: Sequence[float],
        second: Sequence[float],
    ) -> float:
        if len(first) != len(second):
            return -1.0
        dot_product = sum(left * right for left, right in zip(first, second))
        first_norm = math.sqrt(sum(value * value for value in first))
        second_norm = math.sqrt(sum(value * value for value in second))
        if first_norm == 0.0 or second_norm == 0.0:
            return -1.0
        return dot_product / (first_norm * second_norm)

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        document_ids: Sequence[str] | None = None,
    ) -> list[RetrievalResult]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        query = query.strip()
        if not query:
            return []

        allowed_document_ids = (
            None
            if document_ids is None
            else set(document_ids)
        )
        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        query_embedding = None
        if self.embedding_provider is not None and self._chunk_embeddings is not None:
            query_embedding = self.embedding_provider.embed([query])[0]

        raw_lexical_scores: list[float] = []
        for index, chunk in enumerate(self.chunks):
            if (
                allowed_document_ids is not None
                and chunk.document_id not in allowed_document_ids
            ):
                raw_lexical_scores.append(-1.0)
                continue
            raw_lexical_scores.append(self._bm25_score(query_tokens, index))

        allowed_scores = [score for score in raw_lexical_scores if score >= 0.0]
        maximum_lexical_score = max(allowed_scores, default=0.0)
        embedding_scores: list[float | None] = [None] * len(self.chunks)

        if query_embedding is not None and self._chunk_embeddings is not None:
            for index, chunk in enumerate(self.chunks):
                if (
                    allowed_document_ids is not None
                    and chunk.document_id not in allowed_document_ids
                ):
                    embedding_scores[index] = -1.0
                    continue
                embedding_scores[index] = self._cosine_similarity(
                    query_embedding,
                    self._chunk_embeddings[index],
                )

        maximum_embedding_score = max(
            (
                score
                for score in embedding_scores
                if score is not None and score >= 0.0
            ),
            default=0.0,
        )

        candidates: list[tuple[str, RetrievalResult]] = []
        for index, chunk in enumerate(self.chunks):
            if (
                allowed_document_ids is not None
                and chunk.document_id not in allowed_document_ids
            ):
                continue

            raw_lexical_score = raw_lexical_scores[index]
            if maximum_lexical_score > 0.0:
                lexical_score = raw_lexical_score / maximum_lexical_score
            else:
                lexical_score = 0.0

            embedding_score = embedding_scores[index]
            if embedding_score is not None and maximum_embedding_score > 0.0:
                embedding_score = max(0.0, (embedding_score + 1.0) / 2.0)
                embedding_score = embedding_score / max(
                    0.0,
                    (maximum_embedding_score + 1.0) / 2.0,
                )

            if embedding_score is None:
                weighted_score = lexical_score
                normalized_embedding_score = None
            else:
                normalized_embedding_score = embedding_score
                weighted_score = (
                    self.lexical_weight * lexical_score
                    + self.embedding_weight * normalized_embedding_score
                ) / (self.lexical_weight + self.embedding_weight)

            query_terms = set(query_tokens)
            chunk_terms = set(self._tokenized[index])
            if query_terms:
                lexical_coverage = len(query_terms.intersection(chunk_terms)) / len(query_terms)
            else:
                lexical_coverage = 0.0

            matched_query_terms = len(query_terms.intersection(chunk_terms))
            if len(query_terms) >= 2 and matched_query_terms < 2:
                continue

            fail_closed_score = weighted_score * lexical_coverage
            if (
                fail_closed_score < self.relevance_threshold
                or lexical_coverage == 0.0
            ):
                continue

            candidates.append(
                (
                    chunk.chunk_id,
                    RetrievalResult(
                        chunk=chunk,
                        score=fail_closed_score,
                        lexical_score=lexical_score,
                        embedding_score=normalized_embedding_score,
                    ),
                )
            )

        candidates.sort(
            key=lambda item: (
                -item[1].score,
                -item[1].lexical_score,
                item[0],
            )
        )
        return [result for _, result in candidates[:top_k]]
