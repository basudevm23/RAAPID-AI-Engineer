from pathlib import Path

import pytest

from src.corpus import load_corpus
from src.retrieval import HybridRetriever


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"


@pytest.fixture
def corpus():
    return load_corpus(DATA_DIR)


@pytest.fixture
def retriever(corpus):
    return HybridRetriever(corpus, relevance_threshold=0.12)


def test_deterministic_ranking_is_reproducible(retriever):
    first = retriever.retrieve("stage 3a chronic kidney disease albuminuria", top_k=3)
    second = retriever.retrieve("stage 3a chronic kidney disease albuminuria", top_k=3)

    assert [result.chunk.chunk_id for result in first] == [
        result.chunk.chunk_id for result in second
    ]
    assert first
    assert all(result.score >= retriever.relevance_threshold for result in first)


def test_ranked_result_has_citation_provenance(retriever):
    results = retriever.retrieve(
        "pulmonary embolism rule out negative CT angiography",
        top_k=3,
    )

    assert results
    top = results[0]
    assert top.chunk.document_id == "DOC-005"
    assert top.chunk.chunk_id == "DOC-005:chunk-001"
    assert top.chunk.document_title == "Emergency Department Rule-Out Note"
    assert top.chunk.document_type == "clinical_note"
    assert top.chunk.text
    assert top.as_dict()["chunk_id"] == top.chunk.chunk_id


def test_source_isolation_filter_returns_only_requested_document(corpus):
    retriever = HybridRetriever(corpus, relevance_threshold=0.12)
    results = retriever.retrieve(
        "potassium missing laboratory pending",
        top_k=5,
        document_ids=["DOC-006"],
    )

    assert results
    assert {result.chunk.document_id for result in results} == {"DOC-006"}


def test_out_of_domain_query_fails_closed(retriever):
    results = retriever.retrieve(
        "exoplanet atmosphere composition in the Andromeda galaxy",
        top_k=5,
    )
    assert results == []


def test_generic_no_match_query_fails_closed(retriever):
    results = retriever.retrieve(
        "occupation of the fictional patient",
        top_k=5,
    )
    assert results == []


def test_empty_query_and_empty_filter_fail_closed(retriever):
    assert retriever.retrieve("   ", top_k=5) == []
    assert retriever.retrieve(
        "diabetes retinopathy",
        top_k=5,
        document_ids=["DOC-NOT-PRESENT"],
    ) == []


def test_invalid_query_configuration_is_rejected(retriever):
    with pytest.raises(ValueError, match="top_k"):
        retriever.retrieve("diabetes", top_k=0)


def test_optional_embedding_provider_participates_in_hybrid_ranking(corpus):
    class SimpleEmbeddingProvider:
        def __init__(self):
            self._words = {
                "diabetes": [1.0, 0.0, 0.0],
                "retinopathy": [0.9, 0.1, 0.0],
                "kidney": [0.0, 1.0, 0.0],
                "pulmonary": [0.0, 0.0, 1.0],
            }

        def embed(self, texts):
            vectors = []
            for text in texts:
                lowered = text.lower()
                vector = [0.0, 0.0, 0.0]
                for word, word_vector in self._words.items():
                    if word in lowered:
                        vector = [
                            vector[index] + word_vector[index]
                            for index in range(3)
                        ]
                vectors.append(vector)
            return vectors

    retriever = HybridRetriever(
        corpus,
        relevance_threshold=0.12,
        embedding_provider=SimpleEmbeddingProvider(),
    )
    results = retriever.retrieve("diabetes retinopathy", top_k=3)

    assert results
    assert results[0].embedding_score is not None
    assert results[0].chunk.document_id == "DOC-001"
