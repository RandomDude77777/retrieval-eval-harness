from pipeline import registry
from pipeline.stages import NONE, PipelineConfig, Stage
from pipeline.validity import ValidationContext
from search.agent import (
    MIN_LABELS_FOR_RANKING,
    R_DEPTH_UNRESOLVED,
    R_ELIMINATE,
    R_LABEL_FLOOR,
    R_NO_SEPARATION,
    R_TRIVIAL_REGIME,
    R_WEAK_PRIOR,
    ConfigurationSearch,
    CorpusProfile,
)

STAGES = {
    Stage.CHUNK: ["fixed_300_75", "snap_300"],
    Stage.INDEX_AUGMENT: [NONE],
    Stage.QUERY_TRANSFORM: [NONE],
    Stage.RETRIEVE: ["dense", "lexical"],
    Stage.RERANK: [NONE],
    Stage.VERIFY: [NONE],
}


def ctx(**overrides):
    base = dict(
        k=5,
        implemented=registry.implemented_names(),
        llm_components=registry.llm_component_names(),
        offsetless_components=registry.offsetless_component_names(),
        llm_available=False,
    )
    base.update(overrides)
    return ValidationContext(**base)


def profile(**overrides):
    base = dict(
        name="cuad",
        n_documents=510,
        n_chunks=17_903,
        doc_chunk_counts=tuple([30] * 20),
        phrasing_divergence=0.33,
        n_labels=200,
    )
    base.update(overrides)
    return CorpusProfile(**base)


def rules(outcome):
    return [e.rule for e in outcome.log.entries]


def constant_evaluator(hits, n=200):
    pattern = [True] * hits + [False] * (n - hits)

    def evaluate(config: PipelineConfig, indices) -> list[bool]:
        return [pattern[i] for i in indices]

    return evaluate


def test_trivial_regime_forces_stratification():
    search = ConfigurationSearch(
        profile(doc_chunk_counts=tuple([2] * 15 + [40] * 5)), ctx(), stages=STAGES
    )
    outcome = search.run(constant_evaluator(120), paired=False, max_configs=4)

    assert outcome.stratification_required is not None
    assert "composition artifact" in outcome.stratification_required
    assert R_TRIVIAL_REGIME in rules(outcome)


def test_discriminating_corpus_does_not_force_stratification():
    search = ConfigurationSearch(profile(), ctx(), stages=STAGES)
    outcome = search.run(constant_evaluator(120), paired=False, max_configs=4)
    assert outcome.stratification_required is None


def test_below_the_label_floor_the_search_refuses_to_name_a_winner():
    search = ConfigurationSearch(profile(n_labels=36), ctx(), stages=STAGES)
    outcome = search.run(constant_evaluator(20, n=36), paired=False, max_configs=4)

    assert not outcome.conclusive
    assert outcome.winner is None
    assert str(MIN_LABELS_FOR_RANKING) in outcome.inconclusive_reason
    assert R_LABEL_FLOOR in rules(outcome)


def test_high_phrasing_divergence_is_logged_as_a_prior_not_a_prune():
    search = ConfigurationSearch(profile(phrasing_divergence=0.33), ctx(), stages=STAGES)
    outcome = search.run(constant_evaluator(120), paired=False, max_configs=4)

    assert R_WEAK_PRIOR in rules(outcome)
    assert outcome.space.n_valid > 0


def test_indistinguishable_configs_produce_no_winner():
    search = ConfigurationSearch(profile(), ctx(), stages=STAGES)
    outcome = search.run(constant_evaluator(120), paired=False, max_configs=6)

    assert not outcome.conclusive
    assert outcome.winner is None
    assert "indistinguishable" in outcome.inconclusive_reason
    assert R_NO_SEPARATION in rules(outcome)
    assert len(outcome.survivors) > 1


def test_a_dominant_pipeline_is_resolved_even_when_depth_is_not():

    def evaluate(config: PipelineConfig, indices) -> list[bool]:
        hit = config.retrieve == "lexical"
        return [hit] * len(indices)

    search = ConfigurationSearch(profile(), ctx(), stages=STAGES)
    outcome = search.run(evaluate, paired=False, max_configs=8)

    assert outcome.inconclusive_reason is None
    assert outcome.pipeline_resolved
    assert outcome.winner is None
    assert outcome.winning_pipeline is not None
    assert outcome.winning_pipeline.retrieve == "lexical"
    assert outcome.winning_pipeline.candidate_depth == min(
        c.candidate_depth for c in outcome.surviving_configs()
    )
    assert R_DEPTH_UNRESOLVED in rules(outcome)
    assert "PIPELINE RESOLVED" in outcome.summary()


def test_a_single_config_wins_outright():

    def evaluate(config: PipelineConfig, indices) -> list[bool]:
        good = config.retrieve == "lexical" and config.chunk == "fixed_300_75"
        return [good] * len(indices)

    search = ConfigurationSearch(profile(), ctx(), stages=STAGES, depths=(50,))
    outcome = search.run(evaluate, paired=False)

    assert outcome.conclusive
    assert outcome.winner is not None
    assert outcome.winner.retrieve == "lexical"
    assert outcome.winner.chunk == "fixed_300_75"
    assert "WINNER" in outcome.summary()


def test_distinct_pipelines_that_tie_are_reported_inconclusive():

    def evaluate(config: PipelineConfig, indices) -> list[bool]:
        return [i % 2 == 0 for i in indices]

    search = ConfigurationSearch(profile(), ctx(), stages=STAGES, depths=(50,))
    outcome = search.run(evaluate, paired=False)

    assert not outcome.pipeline_resolved
    assert outcome.winning_pipeline is None
    assert outcome.inconclusive_reason is not None
    assert "distinct pipelines" in outcome.inconclusive_reason
    assert R_NO_SEPARATION in rules(outcome)


def test_decision_log_is_ordered_and_replayable():
    search = ConfigurationSearch(profile(), ctx(), stages=STAGES)
    outcome = search.run(constant_evaluator(120), paired=False, max_configs=4)

    steps = [e.step for e in outcome.log.entries]
    assert steps == sorted(steps) == list(range(1, len(steps) + 1))
    assert outcome.log.render()


def test_search_is_deterministic():

    def run_once():
        search = ConfigurationSearch(profile(), ctx(), stages=STAGES)
        outcome = search.run(constant_evaluator(120), paired=False, max_configs=6)
        return sorted(p.name for p in outcome.survivors)

    assert run_once() == run_once()


def test_trivial_fraction_arithmetic():
    p = profile(doc_chunk_counts=(2, 3, 4, 40, 50))
    assert p.trivial_fraction(5) == 0.6
    assert p.trivial_fraction(1) == 0.0
    assert p.median_doc_chunks == 4


def test_document_level_labels_skip_the_trivial_regime_gate():
    tiny_docs = tuple([2] * 20)
    span = ConfigurationSearch(
        profile(doc_chunk_counts=tiny_docs), ctx(), stages=STAGES
    ).run(constant_evaluator(120), paired=False, max_configs=4)
    assert span.stratification_required is not None

    document = ConfigurationSearch(
        profile(doc_chunk_counts=tiny_docs, label_granularity="document"),
        ctx(),
        stages=STAGES,
    ).run(constant_evaluator(120), paired=False, max_configs=4)
    assert document.stratification_required is None


def test_successive_elimination_spends_less_than_brute_force():
    spent = {"n": 0}

    def evaluate(config: PipelineConfig, indices) -> list[bool]:
        spent["n"] += len(indices)
        hit = config.retrieve == "lexical"
        return [hit] * len(indices)

    search = ConfigurationSearch(profile(n_labels=600), ctx(), stages=STAGES, depths=(50,))
    outcome = search.run(evaluate, paired=False)

    brute_force = outcome.space.n_valid * 600
    assert spent["n"] < brute_force
    rungs = [e for e in outcome.log.entries if e.rule == "R_RUNG"]
    assert rungs, "no rung was logged"
    assert any(e.evidence.get("fraction_of_brute_force") for e in rungs)


def test_eliminated_configs_keep_their_evidence_for_the_screen():

    def evaluate(config: PipelineConfig, indices) -> list[bool]:
        return [config.retrieve == "lexical"] * len(indices)

    search = ConfigurationSearch(profile(n_labels=400), ctx(), stages=STAGES, depths=(50,))
    outcome = search.run(evaluate, paired=False)
    assert outcome.screen is not None
    assert any(e.component == "dense" for e in outcome.screen.effects)


def test_rung_sizes_degenerate_to_one_rung_on_a_small_corpus():
    search = ConfigurationSearch(profile(n_labels=20), ctx(), stages=STAGES)
    assert search._rung_sizes(20) == [20]
    assert search._rung_sizes(1000)[0] == search.first_rung
    assert search._rung_sizes(1000)[-1] == 1000
