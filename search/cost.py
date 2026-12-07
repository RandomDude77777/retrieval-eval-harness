from __future__ import annotations

from dataclasses import dataclass, field

from pipeline.stages import NONE, PipelineConfig, Stage

LLM_CALLS_PER_QUERY: dict[str, float] = {
    "hyde": 1.0,
    "haiku_rewrite": 1.0,
    "multi_query": 1.0,
    "crag": 1.0,
    "self_rag": 1.0,
    "rankgpt": 1.0,
}

RETRIEVALS_PER_QUERY: dict[str, float] = {
    "multi_query": 5.0,
}

LLM_CALLS_PER_CHUNK: dict[str, float] = {
    "contextual_retrieval": 1.0,
    "doc2query": 1.0,
    "raptor": 0.15,
}

INDEX_WEIGHT: dict[str, float] = {
    "dense": 1.0,
    "lexical": 0.005,
    "hybrid": 1.0,
    "late_interaction": 25.0,
    "splade": 7.2,
}

QUERY_WEIGHT_PER_CANDIDATE: dict[str, float] = {
    "cross_encoder": 1.0,
    "monot5": 3.0,
    "mmr_0.5": 0.3,
    "mmr_0.7": 0.3,
}

_HAIKU_INPUT_CACHED = 0.10
_HAIKU_OUTPUT = 5.00
_ASSUMED_INPUT_TOKENS = 1_500
_ASSUMED_OUTPUT_TOKENS = 120


@dataclass(frozen=True)
class CostProfile:

    config: PipelineConfig
    llm_calls_per_query: float
    retrievals_per_query: float
    llm_calls_at_index_time: float
    index_weight: float
    query_weight: float
    measured_latency_ms: float | None = None

    @property
    def est_usd_per_1k_queries(self) -> float:
        tokens_in = self.llm_calls_per_query * _ASSUMED_INPUT_TOKENS * 1000
        tokens_out = self.llm_calls_per_query * _ASSUMED_OUTPUT_TOKENS * 1000
        return round(
            tokens_in / 1e6 * _HAIKU_INPUT_CACHED + tokens_out / 1e6 * _HAIKU_OUTPUT, 4
        )

    @property
    def est_usd_index_build(self) -> float:
        tokens_in = self.llm_calls_at_index_time * _ASSUMED_INPUT_TOKENS
        tokens_out = self.llm_calls_at_index_time * _ASSUMED_OUTPUT_TOKENS
        return round(
            tokens_in / 1e6 * _HAIKU_INPUT_CACHED + tokens_out / 1e6 * _HAIKU_OUTPUT, 2
        )

    @property
    def is_free_at_query_time(self) -> bool:
        return self.llm_calls_per_query == 0.0


def profile_config(
    config: PipelineConfig, n_chunks: int = 0, measured_latency_ms: float | None = None
) -> CostProfile:
    active = [c for c in config.components().values() if c != NONE]

    llm_per_query = sum(LLM_CALLS_PER_QUERY.get(c, 0.0) for c in active)
    retrievals = max(
        1.0, max((RETRIEVALS_PER_QUERY.get(c, 1.0) for c in active), default=1.0)
    )
    llm_at_index = sum(LLM_CALLS_PER_CHUNK.get(c, 0.0) for c in active) * n_chunks

    index_weight = INDEX_WEIGHT.get(config.retrieve, 1.0)
    query_weight = sum(
        QUERY_WEIGHT_PER_CANDIDATE.get(c, 0.0) * config.candidate_depth for c in active
    )

    return CostProfile(
        config=config,
        llm_calls_per_query=llm_per_query,
        retrievals_per_query=retrievals,
        llm_calls_at_index_time=llm_at_index,
        index_weight=index_weight,
        query_weight=query_weight,
        measured_latency_ms=measured_latency_ms,
    )


@dataclass
class ParetoPoint:
    config: PipelineConfig
    quality: float
    cost: float
    dominated_by: int = 0

    @property
    def on_frontier(self) -> bool:
        return self.dominated_by == 0


def pareto_front(points: list[ParetoPoint]) -> list[ParetoPoint]:
    """a is dominated by b iff quality_b >= quality_a and cost_b <= cost_a, with
    at least one inequality strict. Sets each point's dominated_by count and
    returns the non-dominated points sorted by (cost, -quality, fingerprint).
    """
    for a in points:
        a.dominated_by = sum(
            1
            for b in points
            if b is not a
            and b.quality >= a.quality
            and b.cost <= a.cost
            and (b.quality > a.quality or b.cost < a.cost)
        )
    return sorted(
        (p for p in points if p.on_frontier),
        key=lambda p: (p.cost, -p.quality, p.config.fingerprint()),
    )


def cheapest_among_equals(
    configs: list[PipelineConfig], n_chunks: int = 0
) -> PipelineConfig | None:
    if not configs:
        return None
    profiles = [profile_config(c, n_chunks=n_chunks) for c in configs]
    profiles.sort(
        key=lambda p: (
            p.llm_calls_per_query,
            p.retrievals_per_query,
            p.index_weight,
            p.query_weight,
            p.config.candidate_depth,
            p.config.fingerprint(),
        )
    )
    return profiles[0].config


def savings_summary(
    chosen: PipelineConfig, alternatives: list[PipelineConfig], n_chunks: int = 0
) -> dict:
    chosen_profile = profile_config(chosen, n_chunks=n_chunks)
    others = [profile_config(c, n_chunks=n_chunks) for c in alternatives if c != chosen]
    if not others:
        return {"note": "no alternatives to compare against"}

    priciest = max(
        others, key=lambda p: (p.llm_calls_per_query, p.index_weight, p.query_weight)
    )
    return {
        "chosen": chosen.label,
        "most_expensive_equal": priciest.config.label,
        "llm_calls_per_query": f"{chosen_profile.llm_calls_per_query:g} vs {priciest.llm_calls_per_query:g}",
        "index_weight": f"{chosen_profile.index_weight:g} vs {priciest.index_weight:g}",
        "query_weight": f"{chosen_profile.query_weight:g} vs {priciest.query_weight:g}",
        "est_usd_per_1k_queries": f"{chosen_profile.est_usd_per_1k_queries} vs "
        f"{priciest.est_usd_per_1k_queries}",
        "caveat": "counts are exact; dollar figures are list-price arithmetic on "
        "assumed token sizes, not measured spend",
    }
