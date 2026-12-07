import tempfile
from pathlib import Path

from eval.report import LOW_DISCRIMINATION_COVERAGE, stratified_summary, wilson_interval

_CSV = """query_id,latency_ms,recall_at_k,reciprocal_rank,gold_chunk_ids,gold_doc,gold_doc_chunks,top_chunk_id
0,1.0,1,1.0,a::0,a,5,a::0
1,1.0,1,0.5,b::1,b,6,b::0
2,1.0,0,0.0,c::9,c,50,c::0
3,1.0,0,0.0,d::9,d,70,d::0
"""


def test_stratifies_by_document_size():
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "raw.csv"
        p.write_text(_CSV)
        s = stratified_summary(p, k=5)

        assert s["unstratifiable"] is False
        assert s["low_discrimination"]["n"] == 2
        assert s["low_discrimination"]["recall@5"] == 1.0
        assert s["discriminating"]["n"] == 2
        assert s["discriminating"]["recall@5"] == 0.0
        assert s["overall"]["recall@5"] == 0.5


def test_blended_number_is_composition_dependent():
    extra = _CSV + "4,1.0,1,1.0,e::0,e,4,e::0\n"
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "raw.csv"
        p.write_text(extra)
        s = stratified_summary(p, k=5)
        assert s["overall"]["recall@5"] == 0.6
        assert s["discriminating"]["recall@5"] == 0.0


def test_unstratifiable_when_column_missing():
    legacy = "query_id,latency_ms,recall_at_k,reciprocal_rank,top_chunk_id\n0,1.0,1,1.0,a::0\n"
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "raw.csv"
        p.write_text(legacy)
        s = stratified_summary(p, k=5)
        assert s["unstratifiable"] is True
        assert s["overall"]["n"] == 1


def test_wilson_interval_is_wide_at_small_n():
    lo, hi = wilson_interval(5, 13)
    assert lo < 0.385 < hi
    assert hi - lo > 0.4


def test_wilson_interval_edges():
    assert wilson_interval(0, 0) == (0.0, 0.0)
    lo, hi = wilson_interval(0, 10)
    assert lo == 0.0 and hi < 0.4


def test_coverage_boundary_constant_is_sane():
    assert 0.0 < LOW_DISCRIMINATION_COVERAGE < 1.0
