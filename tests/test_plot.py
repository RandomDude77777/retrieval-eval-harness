import tempfile
from pathlib import Path

from eval.plot import load_run_csv, plot_multichannel, vlm_describe

_RAW_CSV = """query_id,latency_ms,recall_at_k,reciprocal_rank,gold_chunk_id,top_chunk_id
0,12.5,1,1.0,c1,c1
1,15.2,0,0.0,c2,c9
2,9.8,1,0.5,c3,c7
"""


def test_load_run_csv_reads_all_columns():
    with tempfile.TemporaryDirectory() as tmp:
        csv_path = Path(tmp) / "raw.csv"
        csv_path.write_text(_RAW_CSV)
        columns = load_run_csv(csv_path)
        assert columns["query_id"] == ["0", "1", "2"]
        assert columns["recall_at_k"] == ["1", "0", "1"]
        assert columns["gold_chunk_id"] == ["c1", "c2", "c3"]


def test_plot_multichannel_writes_a_nonempty_file():
    with tempfile.TemporaryDirectory() as tmp:
        csv_path = Path(tmp) / "raw.csv"
        csv_path.write_text(_RAW_CSV)
        output_path = Path(tmp) / "plot.png"

        result = plot_multichannel(csv_path, output_path)

        assert result == output_path
        assert output_path.exists()
        assert output_path.stat().st_size > 0


def test_plot_multichannel_missing_query_id_raises():
    with tempfile.TemporaryDirectory() as tmp:
        csv_path = Path(tmp) / "raw.csv"
        csv_path.write_text("latency_ms\n1.0\n")
        try:
            plot_multichannel(csv_path, Path(tmp) / "plot.png")
            assert False, "expected ValueError"
        except ValueError:
            pass


def test_plot_multichannel_no_known_channels_raises():
    with tempfile.TemporaryDirectory() as tmp:
        csv_path = Path(tmp) / "raw.csv"
        csv_path.write_text("query_id,unrelated_column\n0,x\n")
        try:
            plot_multichannel(csv_path, Path(tmp) / "plot.png")
            assert False, "expected ValueError"
        except ValueError:
            pass


def test_vlm_describe_is_still_a_stub():
    try:
        vlm_describe(Path("/nonexistent.png"), "dense", "cuad", ["latency_ms"])
        assert False, "expected NotImplementedError"
    except NotImplementedError:
        pass
