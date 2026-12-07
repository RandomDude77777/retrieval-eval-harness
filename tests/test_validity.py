import pytest

from pipeline.stages import NONE, PipelineConfig, Stage
from pipeline.validity import (
    C_LLM_AVAILABLE,
    S_IMPLEMENTED,
    S_OFFSETLESS_INDEX,
    S_REQUIRED_STAGES,
    T_DEPTH_AT_LEAST_K,
    T_LATE_INTERACTION_CEILING,
    T_RERANK_HEADROOM,
    T_VERIFY_HEADROOM,
    ConstraintKind,
    ValidationContext,
    repair,
    validate,
)

IMPLEMENTED = frozenset(
    {NONE, "fixed_300_75", "dense", "lexical", "late_interaction", "cross_encoder", "hyde"}
)


def ctx(**overrides):
    base = dict(k=5, implemented=IMPLEMENTED, llm_available=True)
    base.update(overrides)
    return ValidationContext(**base)


def config(**overrides):
    base = dict(chunk="fixed_300_75", retrieve="dense", candidate_depth=50)
    base.update(overrides)
    return PipelineConfig(**base)


def names(result):
    return {v.constraint for v in result.violations}


def test_baseline_config_is_valid():
    assert validate(config(), ctx()).valid


def test_required_stage_cannot_be_shadowed():
    result = validate(config(retrieve=NONE), ctx())
    assert not result.valid
    assert S_REQUIRED_STAGES in names(result)
    violation = next(v for v in result.violations if v.constraint == S_REQUIRED_STAGES)
    assert violation.repair is None


def test_unimplemented_component_is_refused():
    result = validate(config(verify="crag"), ctx(implemented=IMPLEMENTED))
    assert S_IMPLEMENTED in names(result)


def test_offsetless_index_augment_is_refused_with_its_reason():
    result = validate(
        config(index_augment="raptor"),
        ctx(
            implemented=IMPLEMENTED | {"raptor"},
            offsetless_components=frozenset({"raptor"}),
        ),
    )
    assert S_OFFSETLESS_INDEX in names(result)
    violation = next(v for v in result.violations if v.constraint == S_OFFSETLESS_INDEX)
    assert "covers_span" in violation.reason
    assert violation.repair is not None
    assert violation.repair.index_augment == NONE


def test_depth_below_k_is_refused():
    result = validate(config(candidate_depth=3), ctx(k=5))
    assert T_DEPTH_AT_LEAST_K in names(result)


def test_reranker_without_headroom_is_a_provable_noop():
    result = validate(config(rerank="cross_encoder", candidate_depth=5), ctx(k=5))
    assert T_RERANK_HEADROOM in names(result)
    violation = next(v for v in result.violations if v.constraint == T_RERANK_HEADROOM)
    assert violation.kind is ConstraintKind.THRESHOLD
    assert violation.repair is not None
    assert violation.repair.candidate_depth == 10


@pytest.mark.parametrize("depth,expected_valid", [(9, False), (10, True), (50, True)])
def test_rerank_headroom_boundary_is_exactly_2k(depth, expected_valid):
    result = validate(config(rerank="cross_encoder", candidate_depth=depth), ctx(k=5))
    assert (T_RERANK_HEADROOM not in names(result)) is expected_valid


def test_verifier_without_headroom_can_only_lose():
    result = validate(
        config(verify="crag", candidate_depth=5),
        ctx(k=5, implemented=IMPLEMENTED | {"crag"}),
    )
    assert T_VERIFY_HEADROOM in names(result)


def test_late_interaction_is_gated_by_corpus_size():
    small = validate(config(retrieve="late_interaction"), ctx(corpus_chunks=500))
    assert T_LATE_INTERACTION_CEILING not in names(small)

    large = validate(config(retrieve="late_interaction"), ctx(corpus_chunks=17_903))
    assert T_LATE_INTERACTION_CEILING in names(large)
    violation = next(
        v for v in large.violations if v.constraint == T_LATE_INTERACTION_CEILING
    )
    assert violation.repair is None


def test_llm_component_refused_without_key():
    result = validate(
        config(query_transform="hyde"),
        ctx(llm_available=False, llm_components=frozenset({"hyde"})),
    )
    assert C_LLM_AVAILABLE in names(result)


def test_llm_component_allowed_with_key():
    result = validate(
        config(query_transform="hyde"),
        ctx(llm_available=True, llm_components=frozenset({"hyde"})),
    )
    assert result.valid


def test_repair_raises_depth_to_satisfy_rerank_headroom():
    broken = config(rerank="cross_encoder", candidate_depth=5)
    fixed = repair(broken, ctx(k=5))
    assert fixed is not None
    assert fixed.candidate_depth >= 10
    assert validate(fixed, ctx(k=5)).valid


def test_repair_gives_up_on_unrepairable_config():
    assert repair(config(retrieve=NONE), ctx()) is None


def test_repair_is_deterministic():
    broken = config(rerank="cross_encoder", candidate_depth=5)
    assert repair(broken, ctx(k=5)) == repair(broken, ctx(k=5))
