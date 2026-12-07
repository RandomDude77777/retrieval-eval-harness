from pipeline.stages import NONE, PipelineConfig, Stage
from search.screen import paired_effects, pooled_effects
from search.toggle import AblationPair


def config(**overrides):
    base = dict(chunk="fixed_300_75", retrieve="dense", candidate_depth=50)
    base.update(overrides)
    return PipelineConfig(**base)


def make_pair(component="cross_encoder", stage=Stage.RERANK):
    with_c = config(**{stage.value: component})
    without = config()
    return AblationPair(
        stage=stage, component=component, with_component=with_c, without=without
    )


def test_paired_effect_counts_only_discordant_queries():
    pair = make_pair()
    outcomes = {
        pair.with_component: [True, True, True, True, False, False],
        pair.without: [True, False, False, False, True, False],
    }
    report = paired_effects([pair], outcomes)
    effect = report.effects[0]

    assert effect.estimator == "paired"
    assert effect.n_informative == 4
    assert effect.with_post.hits == 3 and effect.with_post.misses == 1
    assert effect.without_post.hits == 1 and effect.without_post.misses == 3
    assert effect.balance is None
    assert effect.delta > 0


def test_paired_effect_is_indistinguishable_when_evidence_is_thin():
    pair = make_pair()
    outcomes = {
        pair.with_component: [True, True, False, True],
        pair.without: [False, False, True, True],
    }
    effect = paired_effects([pair], outcomes).effects[0]
    assert not effect.decisive
    assert effect.verdict == "INDISTINGUISHABLE"


def test_paired_effect_detects_a_clearly_harmful_component():
    pair = make_pair()
    n = 40
    outcomes = {
        pair.with_component: [False] * n,
        pair.without: [True] * n,
    }
    effect = paired_effects([pair], outcomes).effects[0]
    assert effect.decisive
    assert effect.verdict == "HURTS"
    assert effect.delta < 0


def test_required_n_is_none_when_already_decisive():
    pair = make_pair()
    outcomes = {pair.with_component: [True] * 40, pair.without: [False] * 40}
    effect = paired_effects([pair], outcomes).effects[0]
    assert effect.decisive
    assert effect.required_n() is None


def test_required_n_grows_a_thin_but_real_effect_to_decisiveness():
    pair = make_pair()
    with_o = [True] * 6 + [False] * 4
    without_o = [False] * 6 + [True] * 4
    effect = paired_effects([pair], {pair.with_component: with_o, pair.without: without_o}).effects[0]
    assert not effect.decisive
    needed = effect.required_n()
    assert needed is not None and needed > 10


def test_paired_rejects_mismatched_query_counts():
    import pytest

    pair = make_pair()
    outcomes = {pair.with_component: [True, True], pair.without: [True]}
    with pytest.raises(ValueError, match="same queries"):
        paired_effects([pair], outcomes)


def test_pooled_effect_flags_a_confounded_contrast():
    a = config(query_transform="hyde", retrieve="lexical")
    b = config(query_transform=NONE, retrieve="dense")
    outcomes = {a: [True] * 20, b: [False] * 20}

    report = pooled_effects(outcomes)
    hyde = next(e for e in report.effects if e.component == "hyde")

    assert hyde.balance is not None
    assert not hyde.balance.balanced
    assert hyde.verdict == "CONFOUNDED"
    assert not hyde.decisive


def test_pooled_effect_is_clean_when_pools_are_balanced():
    outcomes = {}
    for retriever in ("dense", "lexical"):
        outcomes[config(query_transform="hyde", retrieve=retriever)] = [True] * 30
        outcomes[config(query_transform=NONE, retrieve=retriever)] = [False] * 30

    report = pooled_effects(outcomes)
    hyde = next(e for e in report.effects if e.component == "hyde")

    assert hyde.balance.balanced
    assert hyde.verdict == "HELPS"


def test_none_is_not_reported_as_a_component():
    outcomes = {
        config(rerank="cross_encoder"): [True] * 10,
        config(): [False] * 10,
    }
    report = pooled_effects(outcomes)
    assert all(e.component != NONE for e in report.effects)


def test_constant_stages_are_recorded_not_silently_dropped():
    outcomes = {config(retrieve="dense"): [True] * 5}
    report = pooled_effects(outcomes)
    assert Stage.CHUNK in report.constant_stages
    assert Stage.RETRIEVE in report.constant_stages
    assert report.effects == []
