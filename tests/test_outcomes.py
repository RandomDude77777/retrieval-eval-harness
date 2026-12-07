import pytest

from pipeline import registry
from pipeline.stages import NONE, Stage
from pipeline.validity import ValidationContext
from report.outcomes import read_outcomes, write_outcomes
from search.agent import ConfigurationSearch, CorpusProfile

STAGES = {
    Stage.CHUNK: ["fixed_300_75", "snap_300"],
    Stage.INDEX_AUGMENT: [NONE],
    Stage.QUERY_TRANSFORM: [NONE],
    Stage.RETRIEVE: ["dense", "lexical"],
    Stage.RERANK: [NONE],
    Stage.VERIFY: [NONE],
}


def run_search(n_labels=60):
    profile = CorpusProfile(
        name="toy", n_documents=10, n_chunks=500, doc_chunk_counts=tuple([30] * 10),
        n_labels=n_labels,
    )
    ctx = ValidationContext(
        k=5, implemented=registry.implemented_names(),
        llm_components=registry.llm_component_names(), llm_available=False,
    )

    def evaluate(config, indices):
        return [config.retrieve == "lexical" and i % 2 == 0 for i in indices]

    return ConfigurationSearch(profile, ctx, stages=STAGES, depths=(50,)).run(
        evaluate, paired=False
    )


def test_outcome_lists_are_aligned_to_the_query_order():
    outcome = run_search()
    assert sorted(outcome.query_order) == list(range(60))
    for config, hits in outcome.outcomes.items():
        for position, hit in enumerate(hits):
            q = outcome.query_order[position]
            assert hit == (config.retrieve == "lexical" and q % 2 == 0)


def test_write_then_read_round_trips_by_query_index(tmp_path):
    outcome = run_search()
    path = write_outcomes(outcome, tmp_path, questions=[f"q{i}" for i in range(60)],
                          meta={"corpus": "toy"})
    matrix = read_outcomes(path)
    assert set(matrix) == set(outcome.outcomes)
    for config, by_query in matrix.items():
        for q, hit in by_query.items():
            assert hit == (config.retrieve == "lexical" and q % 2 == 0)
    assert (tmp_path / "questions.csv").exists()
    assert (tmp_path / "meta.json").exists()


def test_outcomes_are_never_overwritten(tmp_path):
    outcome = run_search()
    write_outcomes(outcome, tmp_path)
    with pytest.raises(FileExistsError):
        write_outcomes(outcome, tmp_path)
