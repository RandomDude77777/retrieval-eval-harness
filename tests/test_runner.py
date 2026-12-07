import csv
import tempfile
from pathlib import Path

from eval.runner import run
from tests._fakes import FakeRetriever

_CORPUS = {"c1": "a", "c2": "b", "c3": "c"}
_QUERIES = [("q0", "c1"), ("q1", "c2"), ("q2", "not-a-real-chunk")]


def test_run_writes_expected_csv_rows():
    with tempfile.TemporaryDirectory() as tmp:
        retriever = FakeRetriever(ranking=["c1", "c2", "c3"])
        csv_path = run(
            retriever=retriever,
            arm_name="fake",
            corpus_name="synthetic",
            corpus=_CORPUS,
            queries=_QUERIES,
            k=2,
            results_root=Path(tmp),
        )
        assert csv_path.exists()
        with open(csv_path, newline="") as f:
            rows = list(csv.DictReader(f))

        assert len(rows) == 3
        assert rows[0]["recall_at_k"] == "1"
        assert rows[0]["reciprocal_rank"] == "1.0"
        assert rows[0]["top_chunk_id"] == "c1"
        assert rows[1]["recall_at_k"] == "1"
        assert rows[1]["reciprocal_rank"] == "0.5"
        assert rows[2]["recall_at_k"] == "0"
        assert rows[2]["reciprocal_rank"] == "0.0"


def test_run_creates_dated_folder_named_by_corpus_and_arm():
    with tempfile.TemporaryDirectory() as tmp:
        csv_path = run(
            retriever=FakeRetriever(ranking=["c1"]),
            arm_name="myarm",
            corpus_name="mycorpus",
            corpus=_CORPUS,
            queries=_QUERIES,
            k=1,
            results_root=Path(tmp),
        )
        assert "mycorpus_myarm" in str(csv_path.parent.name)
        assert csv_path.name == "raw.csv"


def test_run_never_overwrites_existing_dated_folder():
    with tempfile.TemporaryDirectory() as tmp:
        kwargs = dict(
            arm_name="fake",
            corpus_name="synthetic",
            corpus=_CORPUS,
            queries=_QUERIES,
            k=1,
            results_root=Path(tmp),
        )
        run(retriever=FakeRetriever(ranking=["c1"]), **kwargs)
        try:
            run(retriever=FakeRetriever(ranking=["c1"]), **kwargs)
            assert False, "expected FileExistsError on second run"
        except FileExistsError:
            pass


def test_run_records_positive_latency():
    with tempfile.TemporaryDirectory() as tmp:
        csv_path = run(
            retriever=FakeRetriever(ranking=["c1", "c2", "c3"]),
            arm_name="fake",
            corpus_name="synthetic",
            corpus=_CORPUS,
            queries=_QUERIES,
            k=2,
            results_root=Path(tmp),
        )
        with open(csv_path, newline="") as f:
            rows = list(csv.DictReader(f))
        for row in rows:
            assert float(row["latency_ms"]) >= 0.0
