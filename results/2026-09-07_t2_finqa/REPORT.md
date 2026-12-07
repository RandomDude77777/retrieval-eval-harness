# RAG Configuration Report — t2-ragbench/FinQA

*Template v1.0 · generated 2026-09-07*

## Verdict

> **NOT SEPARABLE ON QUALITY (4 configurations tied) — CHEAPEST EQUAL: recursive_300 -> lexical (d=50)**

**Why no winner is named.** 4 distinct pipelines remain statistically indistinguishable; the leader beats the runner-up with probability only 0.500, below the 0.95 required to assert an ordering.

## 1. Corpus profile

Measured without any ground truth, except the label count.

| property | value |
|---|---|
| documents | 1,916 |
| chunks | 6,489 |
| median chunks per labelled document | 3 |
| hand-authored labels | **1198** |

T2-RAGBench FinQA, CC-BY-4.0 (arXiv:2506.12071). Run via `python -m search.run_t2_search --config FinQA --limit 4000 --max-queries 1200 --tag t2_finqa`. Gold is a whole CONTEXT, not a character span, so a hit is any retrieved chunk belonging to the gold document — Success@k at the granularity this benchmark's ground truth actually has. This measures CROSS-DOCUMENT identification over 1,916 documents, where CUAD measures within-document localization over 510; the two are not averageable. 4 index builds served 49 evaluations in 1091s.

## 2. Configuration space and validity pruning

Enumerated **24** configurations; **24** are legitimate pipelines and **0** were rejected before any evaluation was spent. The survivors need **4** index builds, not 24, because only two stages are index-time.

## 3. Component main effects

`delta` is the posterior-mean change in recall@k attributable to the component. `P(helps)` is the posterior probability it beats its absence. `balance` is the worst total-variation distance between the with/without pools across the other stages — 0.00 is a clean contrast, and `controlled` means the estimate came from single-stage ablation pairs, which cannot be confounded by construction.

| stage | component | estimator | delta | P(helps) | verdict | balance | labels needed |
|---|---|---|---:|---:|---|---:|---:|
| retrieve | `dense` | pooled | -0.134 | 0.000 | **HURTS** | 0.00 | — |
| retrieve | `lexical` | pooled | +0.091 | 1.000 | **HELPS** | 0.00 | — |
| rerank | `cross_encoder` | pooled | -0.080 | 0.000 | **HURTS** | 0.00 | — |
| retrieve | `hybrid` | pooled | -0.052 | 0.000 | **HURTS** | 0.00 | — |
| chunk | `fixed_500_100` | pooled | +0.006 | 0.728 | **INDISTINGUISHABLE** | 0.00 | unreachable |
| chunk | `recursive_300` | pooled | -0.005 | 0.304 | **INDISTINGUISHABLE** | 0.00 | unreachable |
| chunk | `fixed_300_75` | pooled | -0.003 | 0.391 | **INDISTINGUISHABLE** | 0.00 | unreachable |
| chunk | `snap_300` | pooled | +0.002 | 0.573 | **INDISTINGUISHABLE** | 0.00 | unreachable |

**4 of 8 components are indistinguishable from no-op at this label count.** That is a result about the evidence, not about the components: it says this label set cannot tell whether they help. The `labels needed` column is what it would take, holding the observed rates fixed.

Stages with only one surviving option, for which no contrast is defined: `index_augment`, `query_transform`, `verify`.

## 4. Surviving configurations

| configuration | recall (posterior mean) | 95% credible interval | n |
|---|---:|---|---:|
| `fixed_300_75 -> lexical (d=50)` | 89.8% | [88.0%, 91.4%] | 1198 |
| `fixed_500_100 -> lexical (d=50)` | 89.8% | [88.0%, 91.4%] | 1198 |
| `snap_300 -> lexical (d=50)` | 89.5% | [87.7%, 91.2%] | 1198 |
| `recursive_300 -> lexical (d=50)` | 88.1% | [86.2%, 89.9%] | 1198 |

These 4 configurations are **not** ranked. They survived elimination together, which means the evidence does not separate them. Presenting the top row as a winner would be reporting the loudest draw from a distribution.

Eliminated: **20** configurations.

## 4b. Cost, among the statistical equals

Quality decided **eligibility** — only configurations the evidence could not separate from the leader appear above. Cost decides **among them**. Cost never promotes a configuration over one that is measurably better; it only chooses between configurations measurement has already declared equivalent. When the labels cannot separate quality, this is the only remaining real signal.

**Recommended: `recursive_300 -> lexical (d=50)`**

| dimension | chosen vs most expensive equal |
|---|---|
| llm calls per query | 0 vs 0 |
| index weight | 0.005 vs 0.005 |
| query weight | 0 vs 0 |
| est usd per 1k queries | 0.0 vs 0.0 |

Most expensive equal: `fixed_300_75 -> lexical (d=50)`

*counts are exact; dollar figures are list-price arithmetic on assumed token sizes, not measured spend.*

## 5. Metrics — what decided, and what only reported

| metric | family | role |
|---|---|---|
| `recall_at_k` | retrieval_set | **decided** |
| `mrr` | retrieval_rank | **decided** |
| `latency_ms` | cost | reported only |
| `ragas_context_precision` | retrieval_rank | reported only |
| `ragas_context_recall` | retrieval_set | reported only |
| `ragas_faithfulness` | generation | reported only |

Why the reporting-only metrics may not decide:

- **`latency_ms`** — a tie-breaker, not a selection criterion — choosing on latency would systematically prefer the cheapest arm regardless of whether it retrieves anything, and BM25 at 0.33 ms would win every search by default *(eval/runner.py — per-query wall clock)*
- **`ragas_context_precision`** — context-precision-style metrics do not preserve config ranking: mean Kendall tau = 0.08 against human-query rankings, and -0.67 on one dataset (i.e. it ordered configs BACKWARDS). Reportable, never decisive *(docs/SYNTHETIC_QUERIES.md; arXiv:2508.11758)*
- **`ragas_context_recall`** — same family as context precision and not independently validated for rank preservation here; it also requires an LLM judge, which introduces a second model whose ranking behaviour is itself unmeasured *(docs/SYNTHETIC_QUERIES.md)*
- **`ragas_faithfulness`** — a generation metric. This harness measures RETRIEVAL; scoring a generator would conflate two stages, and docs/SYNTHETIC_QUERIES.md found generator ranking from synthetic queries goes NEGATIVE (tau -0.30 to -0.35) *(docs/SYNTHETIC_QUERIES.md; arXiv:2508.11758)*

## 6. Decision log

Every rule that fired, in order, with the numbers that triggered it. This is the audit trail: the search is deterministic, so replaying it with the same seed, labels and corpus reproduces this log exactly.

```
[01] R_TRIVIAL_REGIME: skipped: labels are document-level, so document size does not create the span-localization artifact this gate guards against  (label_granularity=document)
[02] R_LABEL_FLOOR: label count clears the floor  (n_labels=1198)
[03] R_SPACE_PRUNED: validity pruning applied  (by_constraint={}, enumerated=24, index_builds=4, rejected=0, valid=24)
[04] R_RUNG: rung 1: 24 configs on 50 new queries, eliminated 8  (after=16, before=24, evaluations_spent=1200, queries_each=50)
[05] R_RUNG: rung 2: 16 configs on 100 new queries, eliminated 11  (after=5, before=16, evaluations_spent=2800, queries_each=150)
[06] R_RUNG: rung 3: 5 configs on 300 new queries, eliminated 1  (after=4, before=5, evaluations_spent=4300, queries_each=450)
[07] R_RUNG: rung 4: final  (alive=4, evaluations_spent=7292, queries_each=1198)
[08] R_RUNG: successive elimination complete  (brute_force_would_be=28752, evaluations_spent=7292, fraction_of_brute_force=25.4%)
[09] R_SCREEN: component screen (pooled)  (decisive=4, effects=8, indistinguishable=4)
[10] R_DROP_HARMFUL: dropped configs containing components the screen found harmful  (after=4, before=4, components=['rerank:cross_encoder', 'retrieve:dense', 'retrieve:hybrid'])
[11] R_ELIMINATE: successive elimination against the current leader  (confidence=0.95, eliminated=20, survivors=4)
[12] R_NO_SEPARATION: survivors not separated; refusing to name a winner  (distinct_pipelines=4, p_leader_beats_runner_up=0.5, survivors=4)
```

## 7. Reproduction

```bash
pip install -e .
python -m corpora.ugly.cuad.fetch_cuad
python -m search.run_config_search
```

Gold labels are hand-authored and live in `corpora/ugly/cuad/questions.jsonl`. They are never generated, edited or repaired by any part of this system (docs/PROTOCOL.md).
