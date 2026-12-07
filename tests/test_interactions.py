from pipeline.stages import NONE, PipelineConfig, Stage
from search.screen import (
    interaction_effects,
    pooled_effects,
    qualitative_interactions,
)


def cfg(chunk, retrieve, rerank=NONE):
    return PipelineConfig(chunk=chunk, retrieve=retrieve, rerank=rerank, candidate_depth=50)


def outs(hits, n=50):
    return [True] * hits + [False] * (n - hits)


T2_RUNG1 = {
    cfg("fixed_500_100", "dense"): outs(34),
    cfg("fixed_500_100", "dense", "cross_encoder"): outs(37),
    cfg("fixed_500_100", "lexical"): outs(41),
    cfg("fixed_500_100", "lexical", "cross_encoder"): outs(37),
    cfg("snap_300", "dense"): outs(32),
    cfg("snap_300", "dense", "cross_encoder"): outs(36),
    cfg("snap_300", "lexical"): outs(42),
    cfg("snap_300", "lexical", "cross_encoder"): outs(38),
}


def test_the_main_effect_hides_the_reranker_entirely():
    effect = next(
        e for e in pooled_effects(T2_RUNG1).effects if e.component == "cross_encoder"
    )
    assert abs(effect.delta) < 0.02
    assert effect.verdict == "INDISTINGUISHABLE"


def test_the_interaction_recovers_it():
    interaction = next(
        e
        for e in qualitative_interactions(T2_RUNG1)
        if e.component == "cross_encoder" and e.moderator is Stage.RETRIEVE
    )
    assert interaction.delta_at("dense") > 0
    assert interaction.delta_at("lexical") < 0
    assert interaction.qualitative
    assert interaction.spread > 0.10


def test_spread_measures_what_the_main_effect_hid():
    interaction = next(
        e for e in qualitative_interactions(T2_RUNG1) if e.component == "cross_encoder"
    )
    assert interaction.spread == max(
        interaction.delta_at(lvl) for lvl in interaction.per_level
    ) - min(interaction.delta_at(lvl) for lvl in interaction.per_level)


def test_no_interaction_when_the_effect_is_uniform():
    uniform = {
        cfg("snap_300", "dense"): outs(30),
        cfg("snap_300", "dense", "cross_encoder"): outs(40),
        cfg("snap_300", "lexical"): outs(30),
        cfg("snap_300", "lexical", "cross_encoder"): outs(40),
    }
    assert not [
        e for e in qualitative_interactions(uniform) if e.component == "cross_encoder"
    ]


def test_thin_cells_are_dropped_not_reported():
    thin = {
        cfg("snap_300", "dense"): outs(3, 5),
        cfg("snap_300", "dense", "cross_encoder"): outs(4, 5),
        cfg("snap_300", "lexical"): outs(3, 5),
        cfg("snap_300", "lexical", "cross_encoder"): outs(1, 5),
    }
    assert interaction_effects(thin, min_per_cell=20) == []


def test_none_is_never_reported_as_a_component():
    assert all(e.component != NONE for e in interaction_effects(T2_RUNG1))


def test_ordering_is_deterministic():
    a = [(e.component, e.moderator) for e in interaction_effects(T2_RUNG1)]
    b = [(e.component, e.moderator) for e in interaction_effects(T2_RUNG1)]
    assert a == b


def test_render_flags_the_sign_flip():
    interaction = next(
        e for e in qualitative_interactions(T2_RUNG1) if e.component == "cross_encoder"
    )
    assert "SIGN FLIPS" in interaction.render()
