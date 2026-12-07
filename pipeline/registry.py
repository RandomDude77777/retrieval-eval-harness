from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pipeline.stages import NONE, Stage


@dataclass(frozen=True)
class Component:
    name: str
    stage: Stage
    build: Callable[[], Any] | None
    implemented: bool
    requires_llm: bool
    offsetless: bool
    cost: str
    notes: str = ""
    rung: int = 1


def _fixed(window: int, overlap: int) -> Callable[[], Any]:
    def make() -> Any:
        from chunking.fixed_size import FixedSizeChunker

        return FixedSizeChunker(window_words=window, overlap_words=overlap)

    return make


def _recursive(max_words: int) -> Callable[[], Any]:
    def make() -> Any:
        from chunking.recursive import RecursiveChunker

        return RecursiveChunker(max_words=max_words)

    return make


def _structure_aware() -> Any:
    from chunking.structure_aware import StructureAwareChunker

    return StructureAwareChunker()


def _snap(target: int) -> Callable[[], Any]:
    def make() -> Any:
        from chunking.density_snap import DensitySnapChunker

        return DensitySnapChunker(window_words=target)

    return make


def _dense() -> Any:
    from retrieval_backend.dense import DenseRetriever

    return DenseRetriever()


def _lexical() -> Any:
    from retrieval_backend.lexical import LexicalRetriever

    return LexicalRetriever()


def _hybrid() -> Any:
    from retrieval_backend.hybrid import HybridRetriever

    return HybridRetriever()


def _late_interaction() -> Any:
    from retrieval_backend.late_interaction import LateInteractionRetriever

    return LateInteractionRetriever()


def _hyde() -> Any:
    from pipeline.components.hyde import HyDETransform

    return HyDETransform()


def _haiku_rewrite() -> Any:
    from pipeline.components.query_rewrite import HaikuRewriteTransform

    return HaikuRewriteTransform()


def _cross_encoder() -> Any:
    from pipeline.components.cross_encoder import CrossEncoderReranker

    return CrossEncoderReranker()


def _mmr(lambda_: float) -> Callable[[], Any]:
    def make() -> Any:
        from pipeline.components.mmr import MMRReranker

        return MMRReranker(lambda_=lambda_)

    return make


def _multi_query(n: int) -> Callable[[], Any]:
    def make() -> Any:
        from pipeline.components.multi_query import MultiQueryTransform

        return MultiQueryTransform(n_queries=n)

    return make


def _doc2query() -> Any:
    from pipeline.components.doc2query import Doc2QueryAugment

    return Doc2QueryAugment()


def _self_rag() -> Any:
    from pipeline.components.self_rag import SelfRAGVerifier

    return SelfRAGVerifier()


def _splade() -> Any:
    from retrieval_backend.splade import SpladeRetriever

    return SpladeRetriever()


def _monot5() -> Any:
    from pipeline.components.monot5 import MonoT5Reranker

    return MonoT5Reranker()


def _raptor() -> Any:
    from pipeline.components.raptor import RaptorAugment

    return RaptorAugment()


def _parent_expansion(group_size: int) -> Callable[[], Any]:
    def make() -> Any:
        from pipeline.components.parent_expansion import ParentExpansionAugment

        return ParentExpansionAugment(group_size=group_size)

    return make


def _contextual_retrieval() -> Any:
    from pipeline.components.contextual_retrieval import ContextualRetrievalAugment

    return ContextualRetrievalAugment()


def _crag() -> Any:
    from pipeline.components.crag import CRAGVerifier

    return CRAGVerifier()


def _rankgpt() -> Any:
    from pipeline.components.rankgpt import RankGPTReranker

    return RankGPTReranker()


def _semantic() -> Any:
    from chunking.semantic import SemanticChunker

    return SemanticChunker()


COMPONENTS: tuple[Component, ...] = (
    Component("fixed_200_20", Stage.CHUNK, _fixed(200, 20), True, False, False, "cheap", rung=1),
    Component("fixed_300_75", Stage.CHUNK, _fixed(300, 75), True, False, False, "cheap",
              "Current default. 17,903 chunks on CUAD.", rung=1),
    Component("fixed_500_100", Stage.CHUNK, _fixed(500, 100), True, False, False, "cheap", rung=1),
    Component("recursive_150", Stage.CHUNK, _recursive(150), True, False, False, "cheap", rung=2),
    Component("recursive_300", Stage.CHUNK, _recursive(300), True, False, False, "cheap", rung=2),
    Component("structure_aware", Stage.CHUNK, _structure_aware, True, False, False, "cheap",
              "Measured worst on CUAD (docs/DIAGNOSTICS.md): clause numbering is too "
              "inconsistent, and it emits an 18,815-word outlier chunk on at least one "
              "contract.", rung=2),
    Component("snap_300", Stage.CHUNK, _snap(300), True, False, False, "cheap", rung=2),
    Component("snap_500", Stage.CHUNK, _snap(500), True, False, False, "cheap", rung=2),
    Component("semantic", Stage.CHUNK, _semantic, True, False, False, "very expensive",
              "Embedding-distance breakpoints. Registered 2026-09-07 — it was "
              "implemented and tested but missing from this registry "
              "(docs/audits/CODEBASE_AUDIT_2026_09_07.md M-3). Measured ~226 embedding "
              "calls/doc and 9.4s for 15 documents, i.e. roughly 5 minutes for CUAD's "
              "510, which is why it is excluded from default sweeps rather than the "
              "registry.", rung=2),
    Component(NONE, Stage.INDEX_AUGMENT, None, True, False, False, "free"),
    Component("raptor", Stage.INDEX_AUGMENT, _raptor, True, True, False, "llm/cluster",
              "RAPTOR (Sarthi et al., ICLR 2024): cluster chunks, summarise each "
              "cluster, index the summaries alongside the leaves. NO LONGER OFFSETLESS "
              "as of 2026-09-07 — leaf attribution maps every summary node back to the "
              "real chunks it was built from, and BuiltIndex.expand() substitutes them "
              "before scoring, so covers_span() can score a summary hit. That is what "
              "took it from unmeasurable to measurable. Attribution then makes the "
              "comparison unfair in the other direction, which is what "
              "validity.T_RETRIEVAL_BUDGET caps. Clustering is seeded k-means in numpy "
              "(no new dependency); the paper's soft clustering would place a chunk in "
              "several clusters and this cannot — a stated fidelity gap.", rung=6),
    Component("contextual_retrieval", Stage.INDEX_AUGMENT, _contextual_retrieval, True,
              True, False, "llm/chunk",
              "Anthropic's contextual retrieval: prepend an LLM-written situating "
              "sentence to each chunk BEFORE embedding. Reported 49-67% fewer failed "
              "retrievals with reranking. Unlike raptor it is NOT offsetless — the chunk "
              "still maps to its original source span, so covers_span() still scores it "
              "and recall stays comparable, which is what makes it measurable here. "
              "COST WARNING: one LLM call PER CHUNK — ~18,000 on CUAD, four orders of "
              "magnitude above any per-query component. Prompt-caches the document and "
              "bounds concurrency (both borrowed from the working implementation in the "
              "author's Socrates project); call estimate_cost() before enabling it in a "
              "sweep.", rung=4),
    Component("doc2query", Stage.INDEX_AUGMENT, _doc2query, True, True, False, "expensive",
              "docT5query/Doc2Query--: append predicted "
              "queries to each chunk's indexed text to close the vocabulary gap. Also "
              "offset-preserving. docs/SYNTHETIC_QUERIES.md already verified the "
              "Doc2Query-- filter (arXiv:2301.03266, up to +16% retrieval "
              "effectiveness), so the evidence is logged even though the component is "
              "not built.", rung=4),
    Component("parent_expansion_2", Stage.INDEX_AUGMENT, _parent_expansion(2), True,
              False, False, "cheap",
              "Small-to-big / sentence-window: retrieve the small chunk, serve the "
              "larger passage around it. Two-level scheme mirroring the production one "
              "in the author's Socrates project. Was flagged SUSPECT because returning "
              "a larger span mechanically raises recall@k — recall counts SLOTS, so more "
              "text per slot scores higher with no retrieval improvement. It is not "
              "'fixed'; it is now MEASURABLE, because validity.T_RETRIEVAL_BUDGET caps "
              "mean fanout and this reports its own. group_size=2 sits at the default "
              "cap of 2.0.", rung=2),
    Component("parent_expansion_8", Stage.INDEX_AUGMENT, _parent_expansion(8), True,
              False, False, "cheap",
              "The 8-child grouping Socrates runs in production (L1_MAX_PARAGRAPHS=8). "
              "REJECTED by T_RETRIEVAL_BUDGET at the default cap — it delivers ~8x the "
              "text per slot, so a recall comparison against a non-expanding config is "
              "not like-for-like. Registered anyway, and deliberately: a component the "
              "validator refuses is more useful than one silently omitted, and lowering "
              "k is the honest way to buy that much context.", rung=2),
    Component(NONE, Stage.QUERY_TRANSFORM, None, True, False, False, "free"),
    Component("hyde", Stage.QUERY_TRANSFORM, _hyde, True, True, False, "llm/query",
              "Weak prior on high-phrasing-divergence corpora like CUAD "
              "(docs/GAME_PLAN.md); included precisely because that prior is testable.", rung=2),
    Component("haiku_rewrite", Stage.QUERY_TRANSFORM, _haiku_rewrite, True, True, False,
              "llm/query", "Adapter over retrieval_backend/haiku_rewrite.py, whose decorator shape predates the stage contract. Built 2026-07-27, never executed — no API key was present.", rung=2),
    Component("multi_query", Stage.QUERY_TRANSFORM, _multi_query(4), True, True, False, "llm/query",
              "DECLARED, NOT IMPLEMENTED. RAG-Fusion: generate N query variants, retrieve "
              "each, fuse with RRF. Cheap to add here because "
              "retrieval_backend/hybrid.py already implements RRF as a pure function — "
              "but it does NOT fit the QueryTransform contract, which returns one string. "
              "It needs either a list-returning transform or its own stage; that "
              "interface decision is unmade.", rung=2),
    Component("dense", Stage.RETRIEVE, _dense, True, False, False, "moderate",
              "bge-small-en-v1.5, brute-force cosine.", rung=1),
    Component("lexical", Stage.RETRIEVE, _lexical, True, False, False, "cheap",
              "BM25 via bm25s. 0.33 ms/query measured.", rung=2),
    Component("hybrid", Stage.RETRIEVE, _hybrid, True, False, False, "moderate",
              "RRF k=60 over dense + lexical.", rung=2),
    Component("late_interaction", Stage.RETRIEVE, _late_interaction, True, False, False,
              "very expensive",
              "ColBERT-style MaxSim. Unoptimized reference implementation; validated only "
              "on document-scoped subsets. Gated by validity.T_LATE_INTERACTION_CEILING.", rung=5),
    Component("splade", Stage.RETRIEVE, _splade, True, False, False, "expensive",
              "Learned sparse retrieval — term-weighted like "
              "BM25 but with weights predicted by a transformer, so it keeps exact-match "
              "behaviour while closing vocabulary gaps. Relevant because CUAD's measured "
              "phrasing divergence is exactly the gap BM25 falls into.", rung=2),
    Component(NONE, Stage.RERANK, None, True, False, False, "free"),
    Component("cross_encoder", Stage.RERANK, _cross_encoder, True, False, False, "moderate",
              "Needs candidate_depth >= 2k to affect recall@k at all — see "
              "validity.T_RERANK_HEADROOM.", rung=3),
    Component("mmr_0.5", Stage.RERANK, _mmr(0.5), True, False, False, "moderate",
              "Maximal Marginal Relevance (Carbonell & Goldstein, SIGIR 1998), balanced. "
              "Motivated directly by this repo's own diagnostics: the chunk-0 confound "
              "(docs/CHUNKING.md) is a REDUNDANCY failure — all three arms miss the same "
              "five questions by filling the top-k with near-duplicate title-page chunks "
              "— and doc-hit-rate@1 is 100% while chunk recall@1 is 38-46%.", rung=3),
    Component("mmr_0.7", Stage.RERANK, _mmr(0.7), True, False, False, "moderate",
              "MMR leaning toward relevance over diversity.", rung=3),
    Component("monot5", Stage.RERANK, _monot5, True, False, False, "expensive",
              "Sequence-to-sequence reranker; the standard "
              "stronger alternative to a cross-encoder.", rung=3),
    Component("rankgpt", Stage.RERANK, _rankgpt, True, True, False, "llm/query",
              "DECLARED, NOT IMPLEMENTED. LLM listwise reranking — scores the candidate "
              "list jointly rather than pair-by-pair. Note the cost is per query, and "
              "'Drowning in Documents' (arXiv:2411.11767) finds reranker quality "
              "DEGRADES past a certain candidate count, so this needs a depth ceiling "
              "as well as the existing floor.", rung=3),
    Component(NONE, Stage.VERIFY, None, True, False, False, "free"),
    Component("self_rag", Stage.VERIFY, _self_rag, True, True, False, "llm/query",
              "Self-RAG-style reflection tokens judging "
              "whether each retrieved passage supports the query. Same contract limit as "
              "crag: a verifier may only DROP, never inject new chunk_ids.", rung=7),
    Component("crag", Stage.VERIFY, _crag, True, True, False, "llm/query",
              "DECLARED, NOT IMPLEMENTED. Corrective-RAG relevance grading. Note the "
              "Verifier contract forbids injecting new chunk_ids, so CRAG's web-search "
              "fallback is out of scope for a retrieval-only harness.", rung=7),
)


_BY_STAGE: dict[Stage, tuple[Component, ...]] = {
    stage: tuple(c for c in COMPONENTS if c.stage is stage) for stage in Stage
}
_BY_KEY: dict[tuple[Stage, str], Component] = {(c.stage, c.name): c for c in COMPONENTS}


def for_stage(stage: Stage) -> tuple[Component, ...]:
    return _BY_STAGE.get(stage, ())


def names_for_stage(stage: Stage, implemented_only: bool = False) -> list[str]:
    return [
        c.name for c in for_stage(stage) if c.implemented or not implemented_only
    ]


def get(stage: Stage, name: str) -> Component:
    try:
        return _BY_KEY[(stage, name)]
    except KeyError:
        raise KeyError(
            f"no component '{name}' registered for stage '{stage.value}'; "
            f"known: {names_for_stage(stage)}"
        ) from None


def build(stage: Stage, name: str) -> Any:
    component = get(stage, name)
    if name == NONE:
        return None
    if not component.implemented or component.build is None:
        raise NotImplementedError(
            f"'{name}' ({stage.value}) is declared in the registry but not "
            f"implemented. {component.notes}"
        )
    return component.build()


def implemented_names() -> frozenset[str]:
    return frozenset(c.name for c in COMPONENTS if c.implemented)


def llm_component_names() -> frozenset[str]:
    return frozenset(c.name for c in COMPONENTS if c.requires_llm)


def offsetless_component_names() -> frozenset[str]:
    return frozenset(c.name for c in COMPONENTS if c.offsetless)
