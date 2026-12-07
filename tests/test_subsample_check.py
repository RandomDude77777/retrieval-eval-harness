import json
import random
from types import SimpleNamespace

import pytest

from pipeline.stages import NONE, PipelineConfig
from report.outcomes import write_outcomes
from search import subsample_check as sc
from search.screen import pooled_effects

META = {"corpus": "toy", "k": 5, "documents": 50, "chunks_default_chunker": 2000,
        "labels": 300, "label_granularity": "document"}

RATES = {"lexical": 0.8, "hybrid": 0.6, "dense": 0.3}


def cfg(chunk="fixed_300_75", retrieve="lexical"):
    return PipelineConfig(chunk=chunk, retrieve=retrieve, candidate_depth=50)


def toy_matrix(n=300, seed=0):
    rng = random.Random(seed)
    difficulty = [rng.random() for _ in range(n)]
    return {
        cfg(chunk, retrieve): [d < rate for d in difficulty]
        for chunk in ("fixed_300_75", "snap_300")
        for retrieve, rate in RATES.items()
    }


def test_legacy_screen_reproduces_the_pseudo_replication():
    outcomes = {}
    for i in range(9):
        outcomes[PipelineConfig(chunk="snap_300", retrieve=f"r{i}")] = [q < 19 for q in range(36)]
    for chunk in ("a", "b", "c", "d", "e"):
        for i in range(9):
            outcomes[PipelineConfig(chunk=chunk, retrieve=f"r{i}")] = [q < 17 for q in range(36)]

    def snap(report):
        return next(e for e in report.effects if e.component == "snap_300")

    assert snap(sc.legacy_pooled_effects(outcomes)).decisive
    assert not snap(pooled_effects(outcomes)).decisive


def test_the_old_screen_really_is_swapped_into_the_search():
    matrix = toy_matrix()
    old = sc.run_search(matrix, list(range(60)), META, estimator="old")
    new = sc.run_search(matrix, list(range(60)), META, estimator="new")
    assert {e.estimator for e in old.screen.effects} == {"pooled-legacy"}
    assert {e.estimator for e in new.screen.effects} == {"pooled"}


@pytest.mark.parametrize(
    "verdict,truth,wrong",
    [
        ("HELPS", 0.03, False),
        ("HURTS", -0.03, False),
        ("HELPS", -0.03, True),
        ("HURTS", 0.03, True),
        ("HELPS", 0.004, True),
        ("HURTS", -0.0049, True),
    ],
)
def test_a_decisive_verdict_is_wrong_on_sign_or_on_a_null_effect(verdict, truth, wrong):
    assert sc.is_wrong(verdict, truth) is wrong


def test_nothing_named_deploys_the_app_default():
    fallback = sc.default_deployment()
    nothing = SimpleNamespace(winner=None, cheapest_equal=None, winning_pipeline=None)
    assert sc.deployed_config(nothing, fallback) == (fallback, "default")
    picked = cfg(retrieve="dense")
    tied = SimpleNamespace(winner=None, cheapest_equal=picked, winning_pipeline=None)
    assert sc.deployed_config(tied, fallback) == (picked, "cheapest_equal")


def test_the_default_is_the_one_app_py_queries_with():
    from app import DEFAULT_CONFIG

    assert sc.default_deployment() == PipelineConfig(**DEFAULT_CONFIG)


def test_load_matrix_refuses_a_matrix_with_holes(tmp_path):
    matrix = toy_matrix(n=10)
    first = next(iter(matrix))
    outcome = SimpleNamespace(
        outcomes={c: (h[:4] if c == first else h) for c, h in matrix.items()},
        query_order=list(range(10)),
    )
    write_outcomes(outcome, tmp_path, meta={**META, "labels": 10})
    with pytest.raises(ValueError, match="brute-force"):
        sc.load_matrix(tmp_path)


def test_load_matrix_restores_question_order(tmp_path):
    matrix = toy_matrix(n=10)
    order = [3, 1, 4, 0, 5, 9, 2, 6, 8, 7]
    outcome = SimpleNamespace(
        outcomes={c: [h[q] for q in order] for c, h in matrix.items()},
        query_order=order,
    )
    write_outcomes(outcome, tmp_path, meta={**META, "labels": 10})
    loaded, meta = sc.load_matrix(tmp_path)
    assert loaded == matrix
    assert meta["labels"] == 10


def test_check_on_a_corpus_with_large_effects(tmp_path):
    matrix = toy_matrix()
    summary = sc.check(matrix, META, sizes=(36,), subsets=12, log=lambda m: None)

    effects = summary["full_data"]["effects"]
    assert effects["chunk:snap_300"] == 0.0
    assert effects["retrieve:lexical"] > 0.3
    assert summary["full_data"]["best"]["config"].endswith("lexical (d=50)")

    new = summary["results"]["new"]["36"]
    assert new["runs"] == 12
    assert new["decisive_verdicts"] > 0
    assert new["wrong_verdicts"] == 0
    assert summary["pass_criterion"]["passes"]
    assert sum(new["deployed_by"].values()) == 12

    sc.write(summary, tmp_path / "out", "toy")
    assert json.loads((tmp_path / "out" / "summary.json").read_text())["configs"] == 6
    assert "PASS" in (tmp_path / "out" / "REPORT.md").read_text()
    with pytest.raises(FileExistsError):
        sc.write(summary, tmp_path / "out", "toy")


def test_check_refuses_a_matrix_the_search_would_not_enumerate():
    matrix = toy_matrix()
    matrix.pop(cfg("snap_300", "dense"))
    with pytest.raises(ValueError, match="mismatch"):
        sc.check(matrix, META, sizes=(36,), subsets=1, log=lambda m: None)


def test_subsets_are_reproducible():
    matrix = toy_matrix()
    a = sc.check(matrix, META, sizes=(36,), subsets=3, seed=7, log=lambda m: None)
    b = sc.check(matrix, META, sizes=(36,), subsets=3, seed=7, log=lambda m: None)
    assert a["results"] == b["results"]


def test_no_rerank_none_component_is_scored():
    summary = sc.check(toy_matrix(), META, sizes=(36,), subsets=3, log=lambda m: None)
    for cell in summary["results"].values():
        assert not any(k.endswith(f":{NONE}") for k in cell["36"]["per_component"])
