import pytest

from pipeline import registry as component_registry
from pipeline.stages import NONE, PipelineConfig, Stage
from pipeline.validity import ValidationContext
from report import card, metrics_registry
from search.agent import ConfigurationSearch, CorpusProfile


def test_recall_and_mrr_may_decide():
    assert metrics_registry.assert_decidable("recall_at_k").can_decide
    assert metrics_registry.assert_decidable("mrr").can_decide


@pytest.mark.parametrize(
    "name",
    ["ragas_context_precision", "ragas_context_recall", "ragas_faithfulness", "latency_ms"],
)
def test_reporting_only_metrics_cannot_decide(name):
    with pytest.raises(ValueError, match="cannot be used to select"):
        metrics_registry.assert_decidable(name)


def test_context_precision_refusal_carries_its_evidence():
    with pytest.raises(ValueError) as exc:
        metrics_registry.assert_decidable("ragas_context_precision")
    message = str(exc.value)
    assert "0.08" in message
    assert "-0.67" in message
    assert "SYNTHETIC_QUERIES" in message


def test_unknown_metric_is_refused_rather_than_assumed():
    with pytest.raises(KeyError, match="unknown metric"):
        metrics_registry.get("some_new_metric")


def test_non_deciding_metric_must_give_a_reason():
    from report.metrics_registry import Metric, MetricFamily

    with pytest.raises(ValueError, match="gives no reason"):
        Metric(
            name="mystery",
            family=MetricFamily.RETRIEVAL_SET,
            can_decide=False,
            higher_is_better=True,
        )


def test_unimplemented_components_raise_rather_than_no_op(monkeypatch):
    from pipeline.registry import Component

    ghost = Component(
        name="not_built_yet",
        stage=Stage.RERANK,
        build=None,
        implemented=False,
        requires_llm=False,
        offsetless=False,
        cost="free",
        notes="synthetic fixture",
    )
    monkeypatch.setitem(
        component_registry._BY_KEY, (Stage.RERANK, "not_built_yet"), ghost
    )
    with pytest.raises(NotImplementedError, match="not implemented"):
        component_registry.build(Stage.RERANK, "not_built_yet")


def test_every_registered_component_is_now_implemented():
    unbuilt = [c.name for c in component_registry.COMPONENTS if not c.implemented]
    assert unbuilt == [], f"declared but not implemented: {unbuilt}"


def test_none_builds_to_none():
    assert component_registry.build(Stage.RERANK, NONE) is None


def test_registry_flags_are_consistent():
    assert "hyde" in component_registry.llm_component_names()
    assert "cross_encoder" in component_registry.implemented_names()
    assert "splade" in component_registry.implemented_names()
    assert "splade" not in component_registry.llm_component_names()
    assert "rankgpt" in component_registry.llm_component_names()


def test_raptor_is_no_longer_offsetless():
    assert "raptor" in component_registry.implemented_names()
    assert "raptor" not in component_registry.offsetless_component_names()


def test_unknown_component_names_the_alternatives():
    with pytest.raises(KeyError, match="known:"):
        component_registry.get(Stage.RETRIEVE, "not_a_retriever")


STAGES = {
    Stage.CHUNK: ["fixed_300_75", "snap_300"],
    Stage.INDEX_AUGMENT: [NONE],
    Stage.QUERY_TRANSFORM: [NONE],
    Stage.RETRIEVE: ["dense", "lexical"],
    Stage.RERANK: [NONE, "cross_encoder"],
    Stage.VERIFY: [NONE],
}


def build_outcome(n_labels=200, doc_chunk_counts=tuple([30] * 20)):
    profile = CorpusProfile(
        name="cuad",
        n_documents=510,
        n_chunks=17_903,
        doc_chunk_counts=doc_chunk_counts,
        phrasing_divergence=0.331,
        n_labels=n_labels,
    )
    ctx = ValidationContext(
        k=5,
        corpus_chunks=17_903,
        implemented=component_registry.implemented_names(),
        llm_components=component_registry.llm_component_names(),
        offsetless_components=component_registry.offsetless_component_names(),
        llm_available=False,
    )
    search = ConfigurationSearch(profile, ctx, stages=STAGES, depths=(5, 10, 50))

    def evaluate(config: PipelineConfig, indices) -> list[bool]:
        rate = 0.60 if config.retrieve == "lexical" else 0.45
        return [(i % 100) < rate * 100 for i in indices]

    return search.run(evaluate, paired=False)


def test_report_contains_every_required_section():
    text = card.render(build_outcome())
    for heading in (
        "## 1. Corpus profile",
        "## 2. Configuration space and validity pruning",
        "## 3. Component main effects",
        "## 4. Surviving configurations",
        "## 5. Metrics",
        "## 6. Decision log",
        "## 7. Reproduction",
    ):
        assert heading in text


def test_report_states_the_label_count_prominently():
    text = card.render(build_outcome(n_labels=36))
    assert "36" in text
    assert "150" in text


def test_report_lists_reporting_only_metrics_with_reasons():
    text = card.render(build_outcome())
    assert "reported only" in text
    assert "ragas_context_precision" in text
    assert "0.08" in text


def test_report_shows_the_pruning_table():
    text = card.render(build_outcome())
    assert "T_RERANK_HEADROOM" in text
    assert "provably zero" in text


def test_report_refuses_a_headline_in_the_trivial_regime():
    outcome = build_outcome(doc_chunk_counts=tuple([2] * 18 + [40] * 2))
    text = card.render(outcome)
    assert "STRATIFY FIRST" in text
    assert "Stratification required" in text


def test_report_writes_and_refuses_to_overwrite(tmp_path):
    path = tmp_path / "run" / "REPORT.md"
    card.write(build_outcome(), path)
    assert path.exists() and path.read_text().startswith("# RAG Configuration Report")
    with pytest.raises(FileExistsError, match="new dated results"):
        card.write(build_outcome(), path)
