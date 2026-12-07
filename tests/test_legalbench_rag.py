import json

import pytest

from benchmarks.legalbench_rag import (
    PROVENANCE,
    load_benchmark,
    load_corpus,
    to_questions_records,
)

BENCHMARK = {
    "tests": [
        {
            "query": "What is the governing law?",
            "snippets": [{"file_path": "cuad/AcmeCorp_Agreement.txt", "span": [100, 180]}],
            "tags": ["governing_law"],
        },
        {
            "query": "What are the termination conditions?",
            "snippets": [
                {"file_path": "cuad/AcmeCorp_Agreement.txt", "span": [400, 460]},
                {"file_path": "cuad/AcmeCorp_Agreement.txt", "span": [500, 540]},
            ],
            "tags": [],
        },
        {
            "query": "A privacy question, not CUAD.",
            "snippets": [{"file_path": "privacy_qa/SomeApp.txt", "span": [0, 50]}],
            "tags": [],
        },
    ]
}


@pytest.fixture
def benchmark_file(tmp_path):
    path = tmp_path / "cuad.json"
    path.write_text(json.dumps(BENCHMARK), encoding="utf-8")
    return path


def test_filters_to_cuad_by_default(benchmark_file):
    queries = load_benchmark(benchmark_file)
    assert len(queries) == 2
    assert all("privacy" not in q.query.lower() for q in queries)


def test_no_filter_keeps_every_dataset(benchmark_file):
    assert len(load_benchmark(benchmark_file, dataset_filter=None)) == 3


def test_file_path_becomes_this_projects_doc_id(benchmark_file):
    doc_ids = load_benchmark(benchmark_file)[0].source_doc_ids
    assert doc_ids == {"AcmeCorp_Agreement"}


def test_multi_span_answers_are_preserved(benchmark_file):
    termination = load_benchmark(benchmark_file)[1]
    assert len(termination.spans) == 2
    assert [s[1:] for s in termination.spans] == [(400, 460), (500, 540)]
    assert not termination.is_multi_document


def test_provenance_travels_with_every_record(benchmark_file):
    queries = load_benchmark(benchmark_file)
    assert all(q.provenance == PROVENANCE for q in queries)
    for record in to_questions_records(queries):
        assert "LLM-assisted" in record["provenance"]


def test_records_convert_to_this_projects_shape(benchmark_file):
    records = to_questions_records(load_benchmark(benchmark_file))
    assert len(records) == 3
    assert set(records[0]) >= {"question", "source_doc_id", "gold_span", "provenance"}
    assert records[0]["gold_span"] == [100, 180]


def test_malformed_file_raises_rather_than_returning_empty(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"not_tests": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="expected a list of test cases"):
        load_benchmark(bad)


def test_bare_list_is_accepted(tmp_path):
    path = tmp_path / "list.json"
    path.write_text(json.dumps(BENCHMARK["tests"]), encoding="utf-8")
    assert len(load_benchmark(path)) == 2


def test_corpus_loads_nested_directories(tmp_path):
    (tmp_path / "cuad").mkdir()
    (tmp_path / "cuad" / "A.txt").write_text("alpha", encoding="utf-8")
    (tmp_path / "maud" / "nested").mkdir(parents=True)
    (tmp_path / "maud" / "nested" / "B.txt").write_text("beta", encoding="utf-8")
    assert load_corpus(tmp_path) == {"A": "alpha", "B": "beta"}


def test_duplicate_stems_raise(tmp_path):
    (tmp_path / "cuad").mkdir()
    (tmp_path / "maud").mkdir()
    (tmp_path / "cuad" / "Same.txt").write_text("one", encoding="utf-8")
    (tmp_path / "maud" / "Same.txt").write_text("two", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate document stems"):
        load_corpus(tmp_path)


def test_registry_entry_records_the_provenance_caveat():
    from benchmarks import registry

    entry = registry.LEGALBENCH_RAG
    assert entry.has_retrieval_ground_truth and entry.verified
    assert "LLMs are used" in entry.notes
    assert "must never be" in entry.notes
