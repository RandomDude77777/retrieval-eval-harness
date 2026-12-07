import pytest

from pipeline import registry
from pipeline.stages import NONE, REQUIRED, Stage
from pipeline.validity import ValidationContext
from search.agent import CorpusProfile
from search.proposer import propose


def profile(**kw):
    base = dict(
        name="test", n_documents=510, n_chunks=17_903,
        doc_chunk_counts=tuple([30] * 36), n_labels=36,
    )
    base.update(kw)
    return CorpusProfile(**base)


def ctx(llm_available=True, corpus_chunks=17_903):
    return ValidationContext(
        k=5, corpus_chunks=corpus_chunks,
        implemented=registry.implemented_names(),
        llm_components=registry.llm_component_names(),
        offsetless_components=registry.offsetless_component_names(),
        llm_available=llm_available,
    )


def reasons(proposal):
    return {name: reason for name, reason in proposal.excluded}


def test_every_exclusion_has_a_mechanical_reason():
    proposal = propose(profile(), ctx(), max_llm_calls=5000)
    for name, reason in proposal.excluded:
        assert any(
            token in reason
            for token in (
                "not implemented",
                "API key",
                "cannot be constructed",
                "budget",
                "floor",
                "max_per_stage",
                "T_", "S_", "C_",
            )
        ), f"{name} excluded for a non-mechanical reason: {reason}"


def test_a_prior_never_prunes():
    proposal = propose(
        profile(n_labels=1000), ctx(), max_llm_calls=5000,
        max_query_evaluations=10**9, max_index_builds=10**6,
    )
    assert "hyde" in proposal.stages[Stage.QUERY_TRANSFORM]


def test_required_stages_never_end_up_empty():
    proposal = propose(profile(), ctx(), max_query_evaluations=1)
    for stage in REQUIRED:
        assert [n for n in proposal.stages[stage] if n != NONE]


def test_optional_stages_always_offer_the_baseline():
    proposal = propose(profile(), ctx())
    for stage in Stage:
        if stage not in REQUIRED:
            assert NONE in proposal.stages[stage]


def test_no_api_key_prunes_every_llm_component():
    proposal = propose(profile(), ctx(llm_available=False))
    excluded = reasons(proposal)
    for name in registry.llm_component_names():
        assert name in excluded
        assert "API key" in excluded[name]


def test_llm_components_are_opt_in_even_with_a_key():
    proposal = propose(profile(), ctx(), max_llm_calls=0)
    excluded = reasons(proposal)
    assert "hyde" in excluded and "max_llm_calls" in excluded["hyde"]


def test_validity_refusals_are_reported_with_the_constraint():
    excluded = reasons(propose(profile(), ctx()))
    assert "T_LATE_INTERACTION_CEILING" in excluded["late_interaction"]
    assert "T_RETRIEVAL_BUDGET" in excluded["parent_expansion_8"]


def test_budget_drops_the_most_expensive_rung_first():
    proposal = propose(
        profile(n_labels=1000), ctx(), max_llm_calls=5000,
        max_query_evaluations=20_000, max_index_builds=10**6,
    )
    dropped = {n: r for n, r in proposal.excluded if "budget" in r}
    if "mmr_0.7" in dropped:
        assert "crag" in dropped or "self_rag" in dropped


def test_unimplemented_components_are_named_as_such():
    from unittest.mock import patch

    with patch.object(registry, "implemented_names", lambda: frozenset({"dense", NONE})):
        proposal = propose(profile(), ctx())
    assert "not implemented" in reasons(proposal).get("lexical", "")


def test_it_is_deterministic():
    a = propose(profile(), ctx(), max_llm_calls=100)
    b = propose(profile(), ctx(), max_llm_calls=100)
    assert a.stages == b.stages and a.excluded == b.excluded


def test_render_explains_itself():
    text = propose(profile(), ctx()).render()
    assert "proposed sweep" in text
    assert "a prior never prunes" in text
    assert "excluded" in text


def test_hybrid_is_not_trimmed_to_save_index_cost_it_does_not_cost():
    proposal = propose(
        profile(n_labels=600), ctx(llm_available=False),
        max_query_evaluations=10**9, max_index_builds=12.0,
    )
    retrievers = proposal.stages[Stage.RETRIEVE]
    assert "hybrid" in retrievers and "dense" in retrievers
    dropped_for_budget = {n for n, r in proposal.excluded if "budget" in r}
    assert "hybrid" not in dropped_for_budget
