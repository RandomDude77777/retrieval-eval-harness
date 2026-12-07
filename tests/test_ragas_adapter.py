import pytest

from report import metrics_registry
from report.ragas_adapter import RagasScores, compare, compute_from_gold, ragas_available


def test_perfect_retrieval_scores_one():
    runs = [(["a", "b"], {"a", "b"})]
    scores = compute_from_gold(runs)
    assert scores.context_precision == pytest.approx(1.0)
    assert scores.context_recall == pytest.approx(1.0)


def test_nothing_relevant_scores_zero():
    scores = compute_from_gold([(["x", "y"], {"a"})])
    assert scores.context_precision == 0.0
    assert scores.context_recall == 0.0


def test_precision_rewards_a_higher_rank():
    high = compute_from_gold([(["a", "x", "y", "z", "w"], {"a"})])
    low = compute_from_gold([(["x", "y", "z", "w", "a"], {"a"})])
    assert high.context_precision > low.context_precision
    assert high.context_recall == low.context_recall == 1.0


def test_partial_recall_is_proportional():
    scores = compute_from_gold([(["a"], {"a", "b", "c", "d"})])
    assert scores.context_recall == pytest.approx(0.25)


def test_averages_across_queries():
    scores = compute_from_gold([(["a"], {"a"}), (["x"], {"b"})])
    assert scores.context_recall == pytest.approx(0.5)
    assert scores.n_queries == 2


def test_empty_input_raises():
    with pytest.raises(ValueError, match="no runs"):
        compute_from_gold([])


def test_source_records_how_it_was_computed():
    assert "gold spans" in compute_from_gold([(["a"], {"a"})]).source


def test_compare_reports_the_gap_without_reconciling_it():
    gold = RagasScores(0.90, 0.80, 10, "gold spans")
    judged = RagasScores(0.60, 0.75, 10, "ragas library")
    result = compare(gold, judged)
    assert result["context_precision_gap"] == pytest.approx(0.30)
    assert "not a reason to prefer either" in result["note"]


def test_calling_the_real_library_when_absent_raises_rather_than_degrading():
    if ragas_available():
        pytest.skip("ragas extra is installed")
    from report.ragas_adapter import compute_with_ragas

    with pytest.raises(RuntimeError, match="not installed"):
        compute_with_ragas(["q"], [["ctx"]], ["truth"])


def test_ragas_metrics_can_never_select_a_configuration():
    for name, _value, _reason in compute_from_gold([(["a"], {"a"})]).as_report_rows():
        assert metrics_registry.get(name).can_decide is False
        with pytest.raises(ValueError, match="cannot be used to select"):
            metrics_registry.assert_decidable(name)


def test_the_prohibition_carries_its_evidence_or_says_it_lacks_it():
    rows = compute_from_gold([(["a"], {"a"})]).as_report_rows()
    reasons = {name: reason for name, _v, reason in rows}

    assert "0.08" in reasons["ragas_context_precision"]
    assert "-0.67" in reasons["ragas_context_precision"]

    recall = reasons["ragas_context_recall"]
    assert "NOT independently measured" in recall
    assert "overclaiming" in recall
