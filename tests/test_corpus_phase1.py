import json
from pathlib import Path

import pytest

from src.corpus import (
    CorpusChunk,
    chunk_document,
    load_corpus,
    load_eval_queries,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"


def test_corpus_contains_seven_documents_and_expected_document_types():
    chunks = load_corpus(DATA_DIR)
    document_ids = {chunk.document_id for chunk in chunks}

    assert len(document_ids) == 7
    assert {"DOC-005", "DOC-006", "DOC-007"}.issubset(document_ids)

    clinical_ids = {
        chunk.document_id
        for chunk in chunks
        if chunk.document_type == "clinical_note"
    }
    policy_ids = {
        chunk.document_id
        for chunk in chunks
        if chunk.document_type == "policy"
    }
    assert clinical_ids
    assert policy_ids


def test_long_document_exceeds_1500_words_and_has_multiple_chunks():
    long_path = DATA_DIR / "corpus" / "long_ckd_policy.txt"
    word_count = len(long_path.read_text(encoding="utf-8").split())
    assert word_count > 1_500

    chunks = [
        chunk
        for chunk in load_corpus(DATA_DIR)
        if chunk.document_id == "DOC-007"
    ]
    assert len(chunks) > 3

    for index, chunk in enumerate(chunks):
        word_count_in_chunk = len(chunk.text.split())
        if index < len(chunks) - 1:
            assert 300 <= word_count_in_chunk <= 450
        else:
            assert 100 <= word_count_in_chunk <= 400


def test_chunk_ids_are_stable_unique_and_overlap_is_configurable():
    text = " ".join("word" for _ in range(900))
    chunks = chunk_document(
        text,
        document_id="DOC-X",
        document_title="Test",
        document_type="policy",
        chunk_words=400,
        overlap_words=50,
    )

    assert [chunk.chunk_id for chunk in chunks] == [
        "DOC-X:chunk-001",
        "DOC-X:chunk-002",
        "DOC-X:chunk-003",
    ]
    assert len(chunks) == 3
    assert len({chunk.chunk_id for chunk in chunks}) == 3

    first_tail = chunks[0].text.split()[-50:]
    second_head = chunks[1].text.split()[:50]
    assert first_tail == second_head


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"chunk_words": 0, "overlap_words": 50}, "chunk_words"),
        ({"chunk_words": 400, "overlap_words": 400}, "overlap_words"),
    ],
)
def test_invalid_chunk_configuration_is_rejected(kwargs, message):
    with pytest.raises(ValueError, match=message):
        chunk_document(
            "A synthetic sentence.",
            document_id="DOC-X",
            document_title="Test",
            document_type="clinical_note",
            **kwargs,
        )


def test_edge_case_traps_are_in_source_corpus():
    rule_out = (
        DATA_DIR / "corpus" / "rule_out_note.txt"
    ).read_text(encoding="utf-8").lower()
    missing_lab = (
        DATA_DIR / "corpus" / "missing_lab_note.txt"
    ).read_text(encoding="utf-8").lower()

    assert "pulmonary embolism to rule out" in rule_out
    assert "negative for pulmonary embolism" in rule_out
    assert "pending" in missing_lab
    assert "no numeric cholesterol" in missing_lab
    assert "potassium value is also absent" in missing_lab


def test_eval_set_has_expected_count_and_required_grounding_fields():
    queries = load_eval_queries(DATA_DIR)
    assert 5 <= len(queries) <= 10

    required_fields = {
        "query_id",
        "query",
        "expected_answer_facets",
        "required_chunk_ids",
        "expected_tool",
        "expected_disposition",
        "notes",
    }

    for query in queries:
        assert required_fields.issubset(query)
        assert isinstance(query["expected_answer_facets"], list)
        assert isinstance(query["required_chunk_ids"], list)

    dispositions = {query["expected_disposition"] for query in queries}
    assert {"answer", "low_confidence", "refusal"}.issubset(dispositions)


def test_eval_citations_reference_real_corpus_chunks():
    corpus_chunks = load_corpus(DATA_DIR)
    chunk_ids = {chunk.chunk_id for chunk in corpus_chunks}
    queries = load_eval_queries(DATA_DIR)

    for query in queries:
        for required_chunk_id in query["required_chunk_ids"]:
            assert required_chunk_id in chunk_ids


def test_rule_out_and_missing_lab_eval_cases_are_present():
    queries = load_eval_queries(DATA_DIR)
    query_by_id = {query["query_id"]: query for query in queries}

    assert query_by_id["EVAL-005"]["expected_disposition"] == "low_confidence"
    assert "rule-out" in query_by_id["EVAL-005"]["notes"].lower()

    assert query_by_id["EVAL-006"]["expected_disposition"] == "refusal"
    assert "missing-lab" in query_by_id["EVAL-006"]["notes"].lower()
