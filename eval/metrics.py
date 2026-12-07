GoldIds = str | set[str] | frozenset[str]


def _as_id_set(gold_chunk_ids: GoldIds) -> set[str]:
    return {gold_chunk_ids} if isinstance(gold_chunk_ids, str) else set(gold_chunk_ids)


def recall_at_k(retrieved_chunk_ids: list[str], gold_chunk_ids: GoldIds, k: int) -> int:
    """Success@k. Let G be the set of valid gold ids and R the ranked retrieved ids.

        recall_at_k = 1 if G ∩ R[:k] ≠ ∅ else 0
    """
    gold_ids = _as_id_set(gold_chunk_ids)
    return 1 if gold_ids & set(retrieved_chunk_ids[:k]) else 0


def mean_recall_at_k(
    runs: list[tuple[list[str], GoldIds]], k: int
) -> float:
    """(1/|Q|) · Σ_q recall_at_k(R_q, G_q, k) over the (R_q, G_q) pairs in `runs`.
    Raises ValueError if `runs` is empty.
    """
    if not runs:
        raise ValueError("mean_recall_at_k requires at least one run")
    return sum(recall_at_k(retrieved, gold, k) for retrieved, gold in runs) / len(runs)


def reciprocal_rank(retrieved_chunk_ids: list[str], gold_chunk_ids: GoldIds) -> float:
    """1/r, where r is the 1-indexed rank of the first element of R that is in G.
    0.0 if R ∩ G = ∅.
    """
    gold_ids = _as_id_set(gold_chunk_ids)
    for i, chunk_id in enumerate(retrieved_chunk_ids):
        if chunk_id in gold_ids:
            return 1.0 / (i + 1)
    return 0.0


def mean_reciprocal_rank(runs: list[tuple[list[str], GoldIds]]) -> float:
    """(1/|Q|) · Σ_q reciprocal_rank(R_q, G_q). Raises ValueError if `runs` is empty."""
    if not runs:
        raise ValueError("mean_reciprocal_rank requires at least one run")
    return sum(reciprocal_rank(retrieved, gold) for retrieved, gold in runs) / len(runs)


def cost_per_query(*args, **kwargs) -> float:
    raise NotImplementedError(
        "cost-per-query formula is an open decision — see docs/SPECIFICATION.md"
    )
