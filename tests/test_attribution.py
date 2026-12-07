import numpy as np
import pytest

from pipeline.components.parent_expansion import ParentExpansionAugment, group_consecutive
from pipeline.components.raptor import kmeans
from pipeline.stages import NONE, BuiltIndex, PipelineConfig
from pipeline.validity import T_RETRIEVAL_BUDGET, ValidationContext, validate
from retrieval_backend.base import RetrievedChunk

CHUNKS = {f"docA::{i}": f"passage {i} " * 10 for i in range(6)}
CHUNKS.update({f"docB::{i}": f"other {i} " * 10 for i in range(3)})


def test_parents_never_span_documents():
    parents = group_consecutive(list(CHUNKS), group_size=2)
    for children in parents.values():
        assert len({c.split("::")[0] for c in children}) == 1


def test_children_are_ordered_numerically_not_lexically():
    chunks = [f"docA::{i}" for i in range(12)]
    parents = group_consecutive(chunks, group_size=4)
    first = parents["parent::docA::0"]
    assert first == ("docA::0", "docA::1", "docA::2", "docA::3")


def test_lone_trailing_child_is_not_made_a_parent():
    parents = group_consecutive([f"docA::{i}" for i in range(5)], group_size=2)
    assert all(len(v) == 2 for v in parents.values())
    assert len(parents) == 2


def test_non_leaf_ids_are_skipped():
    parents = group_consecutive(["docA::0", "docA::1", "raptor::L1::0"], group_size=2)
    assert all("raptor" not in c for children in parents.values() for c in children)


def test_group_size_of_one_is_rejected():
    with pytest.raises(ValueError, match="at least 2"):
        ParentExpansionAugment(group_size=1)


def test_augment_adds_parents_and_keeps_every_original_chunk():
    aug = ParentExpansionAugment(group_size=2)
    out = aug.augment(CHUNKS)
    assert set(CHUNKS) <= set(out)
    assert len(out) > len(CHUNKS)
    assert all(k.startswith("parent::") for k in set(out) - set(CHUNKS))


def test_parent_text_concatenates_its_children():
    aug = ParentExpansionAugment(group_size=2)
    out = aug.augment(CHUNKS)
    parent_id, children = next(iter(aug.attribution.items()))
    for child in children:
        assert CHUNKS[child].strip() in out[parent_id]


def test_expected_fanout_is_known_before_building():
    assert ParentExpansionAugment(group_size=8).expected_fanout == 8.0


def index_with_attribution():
    aug = ParentExpansionAugment(group_size=2)
    texts = aug.augment(CHUNKS)
    return BuiltIndex(
        signature=("fixed", "parent_expansion"),
        texts=texts,
        retriever_name="dense",
        retriever=object(),
        attribution=aug.attribution,
    ), aug


def test_expand_replaces_a_parent_with_its_children():
    index, aug = index_with_attribution()
    parent_id = next(iter(aug.attribution))
    assert index.expand([parent_id]) == list(aug.attribution[parent_id])


def test_expand_leaves_ordinary_ids_alone():
    index, _ = index_with_attribution()
    assert index.expand(["docA::0"]) == ["docA::0"]


def test_expand_deduplicates():
    index, aug = index_with_attribution()
    parent_id, children = next(iter(aug.attribution.items()))
    expanded = index.expand([parent_id, children[0]])
    assert expanded == list(children)
    assert len(expanded) == len(set(expanded))


def test_expand_preserves_order():
    index, aug = index_with_attribution()
    ids = list(aug.attribution)[:2]
    expanded = index.expand(ids)
    assert expanded[: len(aug.attribution[ids[0]])] == list(aug.attribution[ids[0]])


def test_retrieved_chars_counts_the_expanded_text():
    index, aug = index_with_attribution()
    parent_id, children = next(iter(aug.attribution.items()))
    assert index.retrieved_chars([parent_id]) == sum(
        len(CHUNKS[c]) for c in children
    )
    assert index.retrieved_chars([parent_id]) > index.retrieved_chars(["docA::0"])


def test_no_attribution_means_no_expansion_cost():
    plain = BuiltIndex(
        signature=("fixed", NONE),
        texts=CHUNKS,
        retriever_name="dense",
        retriever=object(),
    )
    ids = ["docA::0", "docA::1"]
    assert plain.expand(ids) == ids


def config():
    return PipelineConfig(
        chunk="fixed_300_75",
        retrieve="dense",
        index_augment="parent_expansion",
        candidate_depth=50,
    )


@pytest.mark.parametrize(
    "fanout,expected_valid", [(1.0, True), (2.0, True), (2.5, False), (8.0, False)]
)
def test_fanout_cap_gates_the_comparison(fanout, expected_valid):
    result = validate(config(), ValidationContext(k=5, attribution_fanout=fanout))
    assert (T_RETRIEVAL_BUDGET not in {v.constraint for v in result.violations}) is expected_valid


def test_unmeasured_fanout_is_skipped_not_guessed():
    result = validate(config(), ValidationContext(k=5, attribution_fanout=None))
    assert T_RETRIEVAL_BUDGET not in {v.constraint for v in result.violations}


def test_violation_explains_the_slots_versus_text_confusion():
    result = validate(config(), ValidationContext(k=5, attribution_fanout=8.0))
    reason = next(
        v.reason for v in result.violations if v.constraint == T_RETRIEVAL_BUDGET
    )
    assert "counts slots" in reason
    assert "like-for-like" in reason


def test_kmeans_is_deterministic_given_a_seed():
    rng = np.random.default_rng(1)
    vectors = rng.normal(size=(40, 8))
    assert np.array_equal(kmeans(vectors, 4, seed=0), kmeans(vectors, 4, seed=0))


def test_kmeans_separates_well_separated_groups():
    a = np.random.default_rng(0).normal(loc=-8.0, size=(15, 4))
    b = np.random.default_rng(1).normal(loc=8.0, size=(15, 4))
    labels = kmeans(np.vstack([a, b]), 2, seed=0)
    assert len(set(labels[:15])) == 1
    assert len(set(labels[15:])) == 1
    assert labels[0] != labels[-1]


def test_kmeans_handles_more_clusters_than_points():
    vectors = np.random.default_rng(0).normal(size=(3, 4))
    assert len(kmeans(vectors, 10, seed=0)) == 3
