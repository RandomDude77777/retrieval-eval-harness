# RAG Configuration Report — cuad

*Template v1.0 · generated 2026-09-07*

## Verdict

> **INCONCLUSIVE: 36 labels is below the measured floor of 150 needed to distinguish configurations at all (docs/DIAGNOSTICS.md reproduces the ARES finding and sharpens it to ~300 for this corpus). The search will report component effects and required sample sizes, but will not name a winner.**

**Why no winner is named.** 36 labels is below the measured floor of 150 needed to distinguish configurations at all (docs/DIAGNOSTICS.md reproduces the ARES finding and sharpens it to ~300 for this corpus). The search will report component effects and required sample sizes, but will not name a winner.

## 1. Corpus profile

Measured without any ground truth, except the label count.

| property | value |
|---|---|
| documents | 510 |
| chunks | 17,903 |
| median chunks per labelled document | 36 |
| mean intra-category phrasing divergence | 0.779 |
| hand-authored labels | **36** |

Run 2026-09-07 via `python -m search.run_config_search --chunkers snap_300 fixed_300_75 structure_aware --retrievers dense lexical hybrid --query-transforms none hyde --rerankers none --depths 50 --tag hyde_sweep`. 3 index builds and 6 retriever builds served 18 configuration evaluations in 839s; hybrid reused an existing dense+lexical index 3 time(s).

## 2. Configuration space and validity pruning

Enumerated **18** configurations; **18** are legitimate pipelines and **0** were rejected before any evaluation was spent. The survivors need **3** index builds, not 18, because only two stages are index-time.

## 3. Component main effects

`delta` is the posterior-mean change in recall@k attributable to the component. `P(helps)` is the posterior probability it beats its absence. `balance` is the worst total-variation distance between the with/without pools across the other stages — 0.00 is a clean contrast, and `controlled` means the estimate came from single-stage ablation pairs, which cannot be confounded by construction.

| stage | component | estimator | delta | P(helps) | verdict | balance | labels needed |
|---|---|---|---:|---:|---|---:|---:|
| chunk | `structure_aware` | pooled | -0.062 | 0.065 | **INDISTINGUISHABLE** | 0.00 | ~864 |
| query_transform | `hyde` | pooled | -0.049 | 0.102 | **INDISTINGUISHABLE** | 0.00 | ~648 |
| retrieve | `dense` | pooled | -0.048 | 0.119 | **INDISTINGUISHABLE** | 0.00 | ~864 |
| chunk | `snap_300` | pooled | +0.035 | 0.799 | **INDISTINGUISHABLE** | 0.00 | ~1728 |
| chunk | `fixed_300_75` | pooled | +0.028 | 0.749 | **INDISTINGUISHABLE** | 0.00 | ~3456 |
| retrieve | `lexical` | pooled | +0.028 | 0.749 | **INDISTINGUISHABLE** | 0.00 | ~3456 |
| retrieve | `hybrid` | pooled | +0.021 | 0.693 | **INDISTINGUISHABLE** | 0.00 | ~3456 |

**7 of 7 components are indistinguishable from no-op at this label count.** That is a result about the evidence, not about the components: it says this label set cannot tell whether they help. The `labels needed` column is what it would take, holding the observed rates fixed.

Stages with only one surviving option, for which no contrast is defined: `index_augment`, `rerank`, `verify`.

## 4. Surviving configurations

| configuration | recall (posterior mean) | 95% credible interval | n |
|---|---:|---|---:|
| `snap_300 -> lexical (d=50)` | 52.6% | [36.9%, 68.1%] | 36 |
| `snap_300 -> hybrid (d=50)` | 52.6% | [36.9%, 68.1%] | 36 |
| `fixed_300_75 -> hybrid (d=50)` | 50.0% | [34.4%, 65.6%] | 36 |
| `fixed_300_75 -> hyde -> lexical (d=50)` | 50.0% | [34.4%, 65.6%] | 36 |
| `fixed_300_75 -> hyde -> hybrid (d=50)` | 47.4% | [31.9%, 63.1%] | 36 |
| `snap_300 -> dense (d=50)` | 44.7% | [29.5%, 60.5%] | 36 |
| `snap_300 -> hyde -> lexical (d=50)` | 44.7% | [29.5%, 60.5%] | 36 |
| `fixed_300_75 -> dense (d=50)` | 44.7% | [29.5%, 60.5%] | 36 |
| `fixed_300_75 -> lexical (d=50)` | 44.7% | [29.5%, 60.5%] | 36 |
| `structure_aware -> lexical (d=50)` | 44.7% | [29.5%, 60.5%] | 36 |
| `snap_300 -> hyde -> hybrid (d=50)` | 42.1% | [27.1%, 57.9%] | 36 |
| `structure_aware -> hybrid (d=50)` | 42.1% | [27.1%, 57.9%] | 36 |
| `snap_300 -> hyde -> dense (d=50)` | 39.5% | [24.8%, 55.2%] | 36 |
| `structure_aware -> dense (d=50)` | 39.5% | [24.8%, 55.2%] | 36 |
| `structure_aware -> hyde -> dense (d=50)` | 39.5% | [24.8%, 55.2%] | 36 |
| `fixed_300_75 -> hyde -> dense (d=50)` | 36.8% | [22.5%, 52.5%] | 36 |
| `structure_aware -> hyde -> lexical (d=50)` | 36.8% | [22.5%, 52.5%] | 36 |
| `structure_aware -> hyde -> hybrid (d=50)` | 36.8% | [22.5%, 52.5%] | 36 |

These 18 configurations are **not** ranked. They survived elimination together, which means the evidence does not separate them. Presenting the top row as a winner would be reporting the loudest draw from a distribution.

Eliminated: **0** configurations.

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
[01] R_TRIVIAL_REGIME: label set is mostly in the discriminating regime  (k=5, trivial_fraction=0.028)
[02] R_LABEL_FLOOR: below the label floor; winner-naming disabled  (floor=150, n_labels=36)
[03] R_WEAK_PRIOR: high phrasing divergence: weak prior that hyde underperforms here; logged as a prediction, NOT pruned  (phrasing_divergence=0.779)
[04] R_SPACE_PRUNED: validity pruning applied  (by_constraint={}, enumerated=18, index_builds=3, rejected=0, valid=18)
[05] R_SCREEN: component screen (pooled)  (decisive=0, effects=7, indistinguishable=7)
[06] R_ELIMINATE: successive elimination against the current leader  (confidence=0.95, eliminated=0, survivors=18)
```

## 7. Reproduction

```bash
pip install -e .
python -m corpora.ugly.cuad.fetch_cuad
python -m search.run_config_search
```

Gold labels are hand-authored and live in `corpora/ugly/cuad/questions.jsonl`. They are never generated, edited or repaired by any part of this system (docs/PROTOCOL.md).
