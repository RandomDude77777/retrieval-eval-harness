from pipeline import registry
from pipeline.stages import NONE, Stage
from pipeline.validity import ValidationContext
from search.space import (
    contrastable_stages,
    components_in_play,
    default_context,
    enumerate_space,
)

SMALL_STAGES = {
    Stage.CHUNK: ["fixed_300_75", "snap_300"],
    Stage.INDEX_AUGMENT: [NONE],
    Stage.QUERY_TRANSFORM: [NONE],
    Stage.RETRIEVE: ["dense", "lexical"],
    Stage.RERANK: [NONE, "cross_encoder"],
    Stage.VERIFY: [NONE],
}


def ctx(**overrides):
    base = dict(
        k=5,
        implemented=registry.implemented_names(),
        llm_components=registry.llm_component_names(),
        offsetless_components=registry.offsetless_component_names(),
        llm_available=True,
    )
    base.update(overrides)
    return ValidationContext(**base)


def test_enumeration_is_deterministic():
    a = enumerate_space(ctx(), depths=(10, 50), stages=SMALL_STAGES)
    b = enumerate_space(ctx(), depths=(10, 50), stages=SMALL_STAGES)
    assert [c.fingerprint() for c in a.valid] == [c.fingerprint() for c in b.valid]


def test_total_enumerated_is_the_full_product():
    report = enumerate_space(ctx(), depths=(10, 50), stages=SMALL_STAGES)
    assert report.total_enumerated == 16


def test_rerank_headroom_prunes_the_degenerate_depth():
    report = enumerate_space(ctx(k=5), depths=(5,), stages=SMALL_STAGES)
    assert report.total_enumerated == 8
    assert all(c.rerank == NONE for c in report.valid)
    assert "T_RERANK_HEADROOM" in report.rejections_by_constraint()


def test_index_grouping_collapses_builds():
    report = enumerate_space(ctx(), depths=(10, 25, 50), stages=SMALL_STAGES)
    assert report.index_builds_required == 2
    assert report.n_valid > report.index_builds_required


def test_unimplemented_components_are_excluded_by_default():
    narrowed = ctx(implemented=registry.implemented_names() - {"cross_encoder"})
    report = enumerate_space(narrowed, depths=(50,))
    assert report.valid
    assert all(c.rerank != "cross_encoder" for c in report.valid)
    assert "S_IMPLEMENTED" in report.rejections_by_constraint()


def test_missing_api_key_prunes_llm_components():
    with_key = enumerate_space(ctx(llm_available=True), depths=(50,))
    without_key = enumerate_space(ctx(llm_available=False), depths=(50,))

    assert any(c.query_transform == "hyde" for c in with_key.valid)
    assert all(c.query_transform == NONE for c in without_key.valid)
    assert "C_LLM_AVAILABLE" in without_key.rejections_by_constraint()


def test_late_interaction_pruned_on_a_large_corpus():
    report = enumerate_space(ctx(corpus_chunks=17_903), depths=(50,))
    assert all(c.retrieve != "late_interaction" for c in report.valid)
    assert "T_LATE_INTERACTION_CEILING" in report.rejections_by_constraint()


def test_contrastable_stages_excludes_constants():
    report = enumerate_space(ctx(), depths=(50,), stages=SMALL_STAGES)
    stages = contrastable_stages(report.valid)
    assert Stage.CHUNK in stages
    assert Stage.RETRIEVE in stages
    assert Stage.RERANK in stages
    assert Stage.VERIFY not in stages
    assert Stage.QUERY_TRANSFORM not in stages


def test_components_in_play_reports_every_stage():
    report = enumerate_space(ctx(), depths=(50,), stages=SMALL_STAGES)
    in_play = components_in_play(report.valid)
    assert set(in_play[Stage.CHUNK]) == {"fixed_300_75", "snap_300"}
    assert set(in_play[Stage.RETRIEVE]) == {"dense", "lexical"}


def test_default_context_probes_the_environment(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert default_context().llm_available is False
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    assert default_context().llm_available is True


def test_full_space_prunes_substantially():
    report = enumerate_space(ctx(corpus_chunks=17_903, llm_available=True))
    assert report.total_enumerated > 500
    assert report.n_rejected > 0
    assert report.n_valid < report.total_enumerated
