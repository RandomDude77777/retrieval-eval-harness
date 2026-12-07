import pytest

from pipeline.stages import NONE, PipelineConfig, Stage
from pipeline.validity import ValidationContext
from search.toggle import AblationPair, ToggleRefused, ablation_pairs, restore, shadow

IMPLEMENTED = frozenset({NONE, "fixed_300_75", "dense", "cross_encoder", "hyde"})
CTX = ValidationContext(k=5, implemented=IMPLEMENTED, llm_available=True)


def config(**overrides):
    base = dict(chunk="fixed_300_75", retrieve="dense", candidate_depth=50)
    base.update(overrides)
    return PipelineConfig(**base)


def test_shadowing_an_optional_stage_works():
    c = config(rerank="cross_encoder")
    result = shadow(c, Stage.RERANK, CTX)
    assert isinstance(result, PipelineConfig)
    assert result.rerank == NONE
    assert result.chunk == c.chunk and result.retrieve == c.retrieve


@pytest.mark.parametrize("stage", [Stage.CHUNK, Stage.RETRIEVE])
def test_required_stages_refuse_to_be_shadowed(stage):
    result = shadow(config(), stage, CTX)
    assert isinstance(result, ToggleRefused)
    assert not result
    assert "required stage" in result.reason


def test_shadowing_an_already_off_stage_is_refused():
    result = shadow(config(), Stage.RERANK, CTX)
    assert isinstance(result, ToggleRefused)
    assert "already off" in result.reason


def test_restore_refuses_when_it_would_break_a_threshold():
    result = restore(config(candidate_depth=5), Stage.RERANK, "cross_encoder", CTX)
    assert isinstance(result, ToggleRefused)
    assert "repairable" in result.reason


def test_restore_succeeds_with_headroom():
    result = restore(config(candidate_depth=50), Stage.RERANK, "cross_encoder", CTX)
    assert isinstance(result, PipelineConfig)
    assert result.rerank == "cross_encoder"


def test_ablation_pair_rejects_a_two_stage_difference():
    a = config(rerank="cross_encoder", query_transform="hyde")
    b = config()
    with pytest.raises(ValueError, match="exactly one stage"):
        AblationPair(
            stage=Stage.RERANK, component="cross_encoder", with_component=a, without=b
        )


def test_ablation_pair_rejects_a_depth_change():
    a = config(rerank="cross_encoder", candidate_depth=50)
    b = config(candidate_depth=25)
    with pytest.raises(ValueError, match="candidate_depth"):
        AblationPair(
            stage=Stage.RERANK, component="cross_encoder", with_component=a, without=b
        )


def test_ablation_pairs_enumerates_only_active_optional_stages():
    c = config(rerank="cross_encoder", query_transform="hyde")
    pairs, refusals = ablation_pairs(c, CTX)
    assert {p.stage for p in pairs} == {Stage.RERANK, Stage.QUERY_TRANSFORM}
    assert refusals == []
    for pair in pairs:
        assert pair.with_component.candidate_depth == pair.without.candidate_depth
