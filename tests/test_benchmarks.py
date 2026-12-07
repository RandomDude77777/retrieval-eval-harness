import json
import tempfile
from pathlib import Path

from benchmarks.base import Query
from benchmarks.beir_format import BeirFormatBenchmark
from benchmarks.registry import ALL, commercially_usable, retrieval_benchmarks


def test_only_verified_retrieval_benchmarks_are_offered():
    for name, info in retrieval_benchmarks().items():
        assert info.has_retrieval_ground_truth, name
        assert info.verified, name
    for excluded in ("RAGAS", "ARES", "RGB", "CRUD-RAG", "RAG-X", "MultiDocFusion"):
        assert excluded not in retrieval_benchmarks(), excluded


def test_unverified_entries_are_never_offered():
    assert ALL["RARE"].verified is False
    assert "RARE" not in retrieval_benchmarks()


def test_commercially_usable_is_a_strict_subset():
    usable = commercially_usable()
    assert set(usable) <= set(retrieval_benchmarks())
    for info in usable.values():
        assert info.commercial_use
    assert "T2-RAGBench" in usable and "MultiHop-RAG" in usable
    assert "BEIR" not in usable


def test_every_entry_has_a_source_url_and_notes():
    for name, info in ALL.items():
        assert info.url.startswith("http"), name
        assert info.notes, name


def _fixture(tmp: Path) -> Path:
    (tmp / "qrels").mkdir(parents=True)
    (tmp / "corpus.jsonl").write_text(
        "\n".join(json.dumps(r) for r in [
            {"_id": "d1", "title": "Force Majeure", "text": "acts of god and floods"},
            {"_id": "d2", "title": "", "text": "payment terms net thirty"},
            {"_id": "d3", "title": "Audit", "text": "inspection rights on notice"},
        ]), encoding="utf-8")
    (tmp / "queries.jsonl").write_text(
        "\n".join(json.dumps(r) for r in [
            {"_id": "q1", "text": "what counts as force majeure"},
            {"_id": "q2", "text": "when is payment due"},
            {"_id": "q3", "text": "query with no usable judgement"},
        ]), encoding="utf-8")
    (tmp / "qrels" / "test.tsv").write_text(
        "query-id\tcorpus-id\tscore\n"
        "q1\td1\t1\n"
        "q1\td3\t1\n"
        "q2\td2\t1\n"
        "q2\td1\t0\n"
        "q3\tmissing\t1\n"
        , encoding="utf-8")
    return tmp


def test_loads_corpus_and_queries():
    with tempfile.TemporaryDirectory() as t:
        root = _fixture(Path(t))
        corpus, queries = BeirFormatBenchmark(root).load()
        assert set(corpus) == {"d1", "d2", "d3"}
        assert corpus["d1"].startswith("Force Majeure")
        assert corpus["d2"] == "payment terms net thirty"
        assert {q.query_id for q in queries} == {"q1", "q2"}


def test_multiple_relevant_passages_are_kept():
    with tempfile.TemporaryDirectory() as t:
        root = _fixture(Path(t))
        _, queries = BeirFormatBenchmark(root).load()
        q1 = next(q for q in queries if q.query_id == "q1")
        assert q1.relevant_ids == {"d1", "d3"}


def test_zero_score_judgements_are_excluded():
    with tempfile.TemporaryDirectory() as t:
        root = _fixture(Path(t))
        _, queries = BeirFormatBenchmark(root).load()
        q2 = next(q for q in queries if q.query_id == "q2")
        assert q2.relevant_ids == {"d2"}


def test_queries_whose_evidence_is_missing_are_dropped():
    with tempfile.TemporaryDirectory() as t:
        root = _fixture(Path(t))
        _, queries = BeirFormatBenchmark(root).load()
        assert all(q.query_id != "q3" for q in queries)


def test_limit_caps_query_count():
    with tempfile.TemporaryDirectory() as t:
        root = _fixture(Path(t))
        _, queries = BeirFormatBenchmark(root).load(limit=1)
        assert len(queries) == 1


def test_query_dataclass_carries_a_set():
    q = Query(question="x", relevant_ids={"a", "b"})
    assert q.relevant_ids == {"a", "b"}


def _multihop_fixture(tmp: Path) -> tuple[Path, Path]:
    corpus = [
        {"title": "Apple ships M4", "body": "Apple announced the M4 chip.", "source": "TechCrunch"},
        {"title": "Verge reviews M4", "body": "The M4 review is positive.", "source": "The Verge"},
        {"title": "Unrelated piece", "body": "Something else entirely.", "source": "Wired"},
    ]
    qa = [
        {"query": "What did two outlets say about the M4?",
         "answer": "positive",
         "question_type": "comparison_query",
         "evidence_list": [
             {"title": "Apple ships M4", "fact": "announced the M4", "source": "TechCrunch"},
             {"title": "Verge reviews M4", "fact": "review is positive", "source": "The Verge"},
         ]},
        {"query": "Question whose evidence is not in the corpus",
         "answer": "n/a",
         "question_type": "null_query",
         "evidence_list": [{"title": "Missing article", "fact": "x", "source": "Nowhere"}]},
    ]
    cp, qp = tmp / "corpus.json", tmp / "qa.json"
    cp.write_text(json.dumps(corpus), encoding="utf-8")
    qp.write_text(json.dumps(qa), encoding="utf-8")
    return cp, qp


def test_multihop_links_evidence_by_title():
    from benchmarks.multihop_rag import MultiHopRAGBenchmark
    with tempfile.TemporaryDirectory() as t:
        cp, qp = _multihop_fixture(Path(t))
        corpus, queries = MultiHopRAGBenchmark(cp, qp).load()
        assert len(queries) == 1
        q = queries[0]
        assert q.relevant_ids == {"Apple ships M4", "Verge reviews M4"}
        assert q.metadata["n_evidence"] == 2
        assert corpus["Apple ships M4"].startswith("Apple ships M4")


def test_multihop_drops_queries_with_unresolvable_evidence():
    from benchmarks.multihop_rag import MultiHopRAGBenchmark
    with tempfile.TemporaryDirectory() as t:
        cp, qp = _multihop_fixture(Path(t))
        _, queries = MultiHopRAGBenchmark(cp, qp).load()
        assert all("not in the corpus" not in q.question for q in queries)


def test_multihop_records_title_collisions_rather_than_overwriting():
    from benchmarks.multihop_rag import MultiHopRAGBenchmark
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        (tmp / "corpus.json").write_text(json.dumps([
            {"title": "Same headline", "body": "first article"},
            {"title": "Same headline", "body": "different article"},
        ]), encoding="utf-8")
        (tmp / "qa.json").write_text(json.dumps([
            {"query": "q", "evidence_list": [{"title": "Same headline"}]}
        ]), encoding="utf-8")
        b = MultiHopRAGBenchmark(tmp / "corpus.json", tmp / "qa.json")
        corpus, _ = b.load()
        assert b.title_collisions == ["Same headline"]
        assert "first article" in corpus["Same headline"]


def _t2_fixture(tmp: Path) -> Path:
    rows = [
        {"id": "a1", "context_id": "ctx1", "question": "What was revenue?",
         "pre_text": "Revenue discussion.", "table": "| year | rev |",
         "post_text": "See note 4.", "program_answer": "100",
         "company_name": "ACME", "report_year": "2019"},
        {"id": "a2", "context_id": "ctx1", "question": "What was margin?",
         "pre_text": "Revenue discussion.", "table": "| year | rev |",
         "post_text": "See note 4.", "program_answer": "20"},
        {"id": "a3", "context_id": "ctx2", "question": "What was debt?",
         "pre_text": "Debt discussion.", "table": "", "post_text": "",
         "program_answer": "50"},
    ]
    p = tmp / "t2.json"
    p.write_text(json.dumps(rows), encoding="utf-8")
    return p


def test_t2_dedupes_shared_contexts_into_one_passage():
    from benchmarks.t2_ragbench import T2RAGBenchBenchmark
    with tempfile.TemporaryDirectory() as t:
        p = _t2_fixture(Path(t))
        corpus, queries = T2RAGBenchBenchmark(local_path=p).load()
        assert set(corpus) == {"ctx1", "ctx2"}
        assert len(queries) == 3
        assert all(len(q.relevant_ids) == 1 for q in queries)


def test_t2_passage_includes_table_by_default():
    from benchmarks.t2_ragbench import T2RAGBenchBenchmark
    with tempfile.TemporaryDirectory() as t:
        p = _t2_fixture(Path(t))
        corpus, _ = T2RAGBenchBenchmark(local_path=p).load()
        assert "| year | rev |" in corpus["ctx1"]


def test_t2_can_exclude_tables():
    from benchmarks.t2_ragbench import T2RAGBenchBenchmark
    with tempfile.TemporaryDirectory() as t:
        p = _t2_fixture(Path(t))
        corpus, _ = T2RAGBenchBenchmark(local_path=p, include_tables=False).load()
        assert "| year | rev |" not in corpus["ctx1"]
        assert "Revenue discussion." in corpus["ctx1"]


def test_t2_gold_is_the_questions_own_context():
    from benchmarks.t2_ragbench import T2RAGBenchBenchmark
    with tempfile.TemporaryDirectory() as t:
        p = _t2_fixture(Path(t))
        _, queries = T2RAGBenchBenchmark(local_path=p).load()
        debt = next(q for q in queries if "debt" in q.question.lower())
        assert debt.relevant_ids == {"ctx2"}
