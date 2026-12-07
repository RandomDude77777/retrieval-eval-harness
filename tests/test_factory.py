import pytest

from pipeline import registry
from pipeline.factory import PipelineFactory
from pipeline.stages import NONE, BuiltIndex, Pipeline, PipelineConfig, Stage
from retrieval_backend.base import Retriever, RetrievedChunk
from search.evaluators import document_evaluator, span_evaluator

DOCS = {
    "docA": " ".join(f"alpha{i}" for i in range(40)),
    "docB": " ".join(f"beta{i}" for i in range(40)),
}


class ParentsFirst(Retriever):

    def __init__(self):
        self.ids: list[str] = []
        self.indexed_with: dict[str, str] = {}

    def index(self, chunks):
        self.indexed_with = dict(chunks)
        self.ids = sorted(chunks, key=lambda c: (not c.startswith("parent::"), c))

    def retrieve(self, query, k):
        return [RetrievedChunk(c, 1.0 / (i + 1)) for i, c in enumerate(self.ids[:k])]


class Recorder:

    def __init__(self):
        self.calls = 0

    def transform(self, query):
        self.calls += 1
        return query

    def rerank(self, query, candidates, texts, k):
        self.calls += 1
        return list(candidates)

    def verify(self, query, results, texts):
        self.calls += 1
        return list(results)


def fake_build(stage, name):
    if stage is Stage.CHUNK:
        from chunking.fixed_size import FixedSizeChunker

        return FixedSizeChunker(window_words=10, overlap_words=0)
    if stage is Stage.RETRIEVE:
        return ParentsFirst()
    if stage is Stage.INDEX_AUGMENT:
        return registry.build(stage, name)
    return Recorder()


def config(**kw):
    base = dict(chunk="fixed_300_75", retrieve="lexical", candidate_depth=10)
    base.update(kw)
    return PipelineConfig(**base)


def factory():
    return PipelineFactory(DOCS, log=lambda m: None, build=fake_build)


def plain_index(cfg):
    return BuiltIndex(
        signature=cfg.index_signature(), texts={}, retriever_name=cfg.retrieve,
        retriever=ParentsFirst(),
    )


@pytest.mark.parametrize("stage", ["query_transform", "rerank", "verify"])
def test_pipeline_refuses_a_named_stage_without_its_component(stage):
    cfg = config(**{stage: "something"})
    with pytest.raises(ValueError, match="must actually run"):
        Pipeline(cfg, plain_index(cfg))


def test_pipeline_refuses_a_component_the_config_does_not_name():
    cfg = config()
    with pytest.raises(ValueError, match="must actually run"):
        Pipeline(cfg, plain_index(cfg), reranker=Recorder())


def test_pipeline_refuses_an_index_built_without_the_augment():
    cfg = config(index_augment="parent_expansion_2")
    with pytest.raises(ValueError, match="index_augment"):
        Pipeline(cfg, plain_index(cfg))


def test_pipeline_refuses_an_index_for_another_retriever():
    cfg = config()
    index = BuiltIndex(signature=cfg.index_signature(), texts={}, retriever_name="dense",
                       retriever=ParentsFirst())
    with pytest.raises(ValueError, match="retriever"):
        Pipeline(cfg, index)


def test_factory_runs_every_query_time_stage():
    f = factory()
    cfg = config(query_transform="t", rerank="r", verify="v")
    f.pipeline(cfg).run("alpha3", 5)
    for stage, name in ((Stage.QUERY_TRANSFORM, "t"), (Stage.RERANK, "r"), (Stage.VERIFY, "v")):
        assert f.component(stage, name).calls == 1


def test_factory_applies_the_index_augment_and_its_attribution():
    f = factory()
    cfg = config(index_augment="parent_expansion_2")
    pipe = f.pipeline(cfg)
    assert pipe.index.augmented_with == "parent_expansion_2"
    assert any(c.startswith("parent::") for c in pipe.index.texts)
    returned = [r.chunk_id for r in pipe.run("anything", 1)]
    assert returned and not any(c.startswith("parent::") for c in returned)
    assert len(returned) == 2


def test_factory_binds_documents_to_augments_that_need_them():
    seen = {}

    class NeedsDocs:
        attribution = {}

        def bind_documents(self, documents):
            seen["docs"] = documents

        def augment(self, chunks):
            return chunks

    def build(stage, name):
        return NeedsDocs() if stage is Stage.INDEX_AUGMENT else fake_build(stage, name)

    f = PipelineFactory(DOCS, log=lambda m: None, build=build)
    f.pipeline(config(index_augment="contextual_retrieval"))
    assert seen["docs"] == DOCS


def test_factory_chunks_once_per_chunker_and_indexes_once_per_signature():
    f = factory()
    f.pipeline(config(rerank="r"))
    f.pipeline(config(verify="v"))
    f.pipeline(config(candidate_depth=50))
    assert f.stats["chunkings"] == 1
    assert f.stats["retriever_builds"] == 1


def test_hybrid_reuses_dense_and_lexical_and_follows_depth():
    built = []

    def build(stage, name):
        if stage is Stage.RETRIEVE:
            built.append(name)
        return fake_build(stage, name)

    f = PipelineFactory(DOCS, log=lambda m: None, build=build)
    f.pipeline(config(retrieve="dense"))
    f.pipeline(config(retrieve="lexical"))
    hybrid = f.pipeline(config(retrieve="hybrid", candidate_depth=300)).index.retriever
    assert built == ["dense", "lexical"]
    assert hybrid._candidate_depth == 300


def test_span_evaluator_keeps_unresolvable_labels_as_misses():
    labels = [
        {"question": "q0", "source_doc_id": "docA", "gold_span": [0, 6]},
        {"question": "q1", "source_doc_id": "missing", "gold_span": [0, 5]},
        {"question": "q2", "source_doc_id": "docB", "gold_span": [0, 5]},
    ]
    evaluate, stats = span_evaluator(factory(), labels, 50, log=lambda m: None)
    out = evaluate(config(), [0, 1, 2])
    assert len(out) == 3
    assert out[1] is False
    assert out[0] and out[2]


def test_document_evaluator_counts_any_gold_document():
    labelled = [("q", frozenset({"docB"})), ("q", frozenset({"nowhere"}))]
    evaluate, _ = document_evaluator(factory(), labelled, 50)
    assert evaluate(config(), [0, 1]) == [True, False]
