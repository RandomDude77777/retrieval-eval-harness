from benchmarks.base import BenchmarkInfo


BEIR = BenchmarkInfo(
    name="BEIR",
    description=(
        "Heterogeneous zero-shot IR benchmark; the de facto standard for "
        "dense-vs-sparse retrieval comparison. 15 openly downloadable "
        "datasets (source-reported: NFCorpus 323 queries/3.6K docs, SciFact "
        "300/5K, MSMARCO 6,980/8.84M, HotpotQA 7,405/5.23M)."
    ),
    url="https://github.com/beir-cellar/beir",
    data_license="PER-DATASET, NOT UNIFORM — see notes",
    commercial_use=False,
    has_retrieval_ground_truth=True,
    verified=True,
    notes=(
        "The repo explicitly disclaims licensing: it does not vouch for the "
        "datasets or claim you have a license to use them. Licensing is "
        "per-dataset and is the user's responsibility — a real compliance "
        "gotcha. Distribution is also uneven: BioASQ, Signal-1M, TREC-NEWS "
        "and Robust04 are not redistributed (reproduce from source), and "
        "four others require emailing the maintainer for a private link. "
        "commercial_use is set False as a conservative default, NOT because "
        "all datasets forbid it — check the specific dataset you use."
    ),
)

MTEB = BenchmarkInfo(
    name="MTEB",
    description=(
        "Massive Text Embedding Benchmark; 100+ tasks, multilingual. Its "
        "Retrieval task category wraps BEIR-format data. Use it to choose "
        "an embedding model, not to evaluate a whole pipeline."
    ),
    url="https://github.com/embeddings-benchmark/mteb",
    data_license="Code Apache-2.0; DATA licenses vary per task",
    commercial_use=False,
    has_retrieval_ground_truth=True,
    verified=True,
    notes=(
        "Only the Retrieval task category has retrieval ground truth — "
        "classification, clustering and STS tasks do not. Inherits BEIR's "
        "per-dataset licensing problem."
    ),
)

T2_RAGBENCH = BenchmarkInfo(
    name="T2-RAGBench",
    description=(
        "Financial-document RAG benchmark over FinQA/ConvFinQA/TAT-DQA. "
        "Source-reported: 23,088 QA pairs across ~8,095 documents. "
        "Deliberately separates retrieval from numerical reasoning."
    ),
    url="https://huggingface.co/datasets/G4KMU/t2-ragbench",
    data_license="CC-BY-4.0",
    commercial_use=True,
    has_retrieval_ground_truth=True,
    verified=True,
    notes=(
        "CLEANEST LICENSE of everything checked — CC-BY-4.0, commercially "
        "usable, no access gate. `context_id` links each question to its "
        "gold document. Paper: arXiv:2506.12071 (Univ. Hamburg). Fields: "
        "id, context_id, question, context, table, pre_text, post_text, "
        "program_answer, company_name, report_year."
    ),
)

MULTIHOP_RAG = BenchmarkInfo(
    name="MultiHop-RAG",
    description=(
        "Multi-hop question answering over news articles; each query needs "
        "evidence from 2-4 distinct source documents. Source-reported: "
        "2,556 queries over 609 documents. COLM 2024."
    ),
    url="https://github.com/yixuantt/MultiHop-RAG",
    data_license="ODC-BY",
    commercial_use=True,
    has_retrieval_ground_truth=True,
    verified=True,
    notes=(
        "Second-cleanest license (attribution only). Evidence is localised: "
        "`evidence_list` gives the supporting fact plus its source article. "
        "The ONLY verified multi-hop option here — this project's own 36 "
        "CUAD labels are all single-hop, so this covers a case they cannot. "
        "Ships its own retrieval_evaluate.py. arXiv:2401.15391."
    ),
)

RAGROUTER_BENCH = BenchmarkInfo(
    name="RAGRouter-Bench",
    description=(
        "Benchmark for query ROUTING itself — labels queries by type so a "
        "router can be scored against an oracle. Source-reported: 7,727 "
        "queries over 21,460 documents."
    ),
    url="https://github.com/ziqiwang0908/RAGRouter-Bench",
    data_license="MIT (repo)",
    commercial_use=True,
    has_retrieval_ground_truth=True,
    verified=True,
    notes=(
        "arXiv:2602.00296. Data is behind a separate anonymous download "
        "link rather than in-repo — mild fragility risk. It REPACKAGES "
        "existing corpora (MuSiQue, QuALITY, UltraDomain-Legal, "
        "GraphRAG-Bench-Medical), so it overlaps other benchmarks; do not "
        "treat its results as independent evidence from those. "
        "`supporting_facts` gives relevant doc IDs."
    ),
)

LEGALBENCH_RAG = BenchmarkInfo(
    name="LegalBench-RAG",
    description=(
        "Retrieval benchmark over four legal corpora — ContractNLI, CUAD, MAUD, "
        "PrivacyQA. Source-reported: 6,858 query-answer pairs over 79M+ characters; "
        "the 'mini' split carries 776 queries, 194 per source dataset. Ground truth "
        "is a corpus file path plus a character index range, so precision and recall "
        "are computable at the exact character level."
    ),
    url="https://github.com/ZeroEntropy-AI/legalbenchrag",
    data_license="MIT (repo); underlying datasets keep their own terms",
    commercial_use=False,
    has_retrieval_ground_truth=True,
    verified=True,
    notes=(
        "VERIFIED 2026-09-07 against the repo itself (gh api), not a search summary: "
        "MIT licence, default branch master, and benchmark_types.py defines "
        "Snippet{file_path: str, span: tuple[int,int]} and QAGroundTruth{query, "
        "snippets, tags}. That is THE SAME SCHEMA as this project's own "
        "questions.jsonl, over a corpus that includes CUAD — so "
        "resolve_gold_span_to_chunk_ids() consumes it unchanged. Loader: "
        "benchmarks/legalbench_rag.py.\n\n"
        "PROVENANCE CAVEAT, quoted verbatim from the repo README: 'LLMs are used in "
        "the process of creating the LegalBench-RAG benchmark.' These are NOT "
        "hand-authored labels in the sense docs/PROTOCOL.md means, and must never be "
        "merged into corpora/ugly/cuad/questions.jsonl. Intended use is a second, "
        "separately-reported label set whose ranking is COMPARED against the 36 human "
        "labels.\n\n"
        "ACQUISITION: not on HuggingFace. The repo distributes data via a Dropbox "
        "link, so there is deliberately no fetch script — download by hand and accept "
        "the four underlying datasets' terms first. commercial_use is False "
        "conservatively for that reason, not because the repo licence forbids it.\n\n"
        "Structural difference from this project's schema: LegalBench-RAG permits "
        "MULTIPLE gold spans per query; questions.jsonl permits one. Handled by "
        "unioning resolved chunk ids, which matches eval/metrics.py Success@k."
    ),
)


RAGAS = BenchmarkInfo(
    name="RAGAS",
    description="Reference-free LLM-as-judge evaluation framework (not a benchmark).",
    url="https://github.com/explodinggradients/ragas",
    data_license="Apache-2.0 (framework)",
    commercial_use=True,
    has_retrieval_ground_truth=False,
    verified=True,
    notes=(
        "A FRAMEWORK, not a dataset. Its associated WikiEval set is real but "
        "tiny (50 rows), has no passage IDs and no stated license — it exists "
        "to correlate metrics with human judgement, not to rank retrievers."
    ),
)

ARES = BenchmarkInfo(
    name="ARES",
    description="Automated RAG evaluation via fine-tuned judges + PPI (not a benchmark).",
    url="https://github.com/stanford-futuredata/ARES",
    data_license="Apache-2.0 (framework)",
    commercial_use=True,
    has_retrieval_ground_truth=False,
    verified=True,
    notes=(
        "A FRAMEWORK. Supplies no gold passages; requires the user to provide "
        "~50+ human-annotated triples. arXiv:2311.09476."
    ),
)

RGB = BenchmarkInfo(
    name="RGB",
    description="Tests LLM robustness to noisy context (not a retrieval benchmark).",
    url="https://github.com/chen700564/RGB",
    data_license="CC BY-NC-SA 4.0",
    commercial_use=False,
    has_retrieval_ground_truth=False,
    verified=True,
    notes=(
        "NON-COMMERCIAL. Positive/negative documents are supplied INLINE per "
        "question — there is no shared corpus to retrieve from, so it cannot "
        "score a retriever. AAAI 2024, arXiv:2309.01431."
    ),
)

CRUD_RAG = BenchmarkInfo(
    name="CRUD-RAG",
    description="Chinese create/read/update/delete RAG benchmark; generation-scored.",
    url="https://github.com/IAAR-Shanghai/CRUD_RAG",
    data_license="Apache-2.0",
    commercial_use=True,
    has_retrieval_ground_truth=False,
    verified=True,
    notes=(
        "Chinese-language, 80,000+ news docs. Scored with BLEU/ROUGE/"
        "BERTScore/RAGQuestEval; no per-query gold document IDs found. "
        "MODERATE CONFIDENCE — repo docs do not settle it definitively. "
        "arXiv:2401.17043."
    ),
)

RAG_X = BenchmarkInfo(
    name="RAG-X",
    description="Medical RAG diagnostic framework (CUE metrics). Paper only.",
    url="https://arxiv.org/abs/2603.03541",
    data_license="n/a — no data released",
    commercial_use=False,
    has_retrieval_ground_truth=False,
    verified=True,
    notes=(
        "Paper exists but NO code or data repository is linked. Not "
        "importable. Conceptually the closest published work to this "
        "project's per-stage attribution angle, so worth reading."
    ),
)

MULTIDOCFUSION = BenchmarkInfo(
    name="MultiDocFusion",
    description="Hierarchical chunking METHOD (not a benchmark; no corpus).",
    url="https://aclanthology.org/2025.emnlp-main.1062/",
    data_license="n/a — method, not data",
    commercial_use=False,
    has_retrieval_ground_truth=False,
    verified=True,
    notes=(
        "EMNLP 2025, peer-reviewed. Source of the chunking comparison "
        "(structure > length > semantic). Cite it as evidence; there is "
        "nothing to import. NOTE: an arXiv ID circulating for this "
        "postdates the EMNLP publication — trust the ACL Anthology entry."
    ),
)


RARE = BenchmarkInfo(
    name="RARE",
    description="AMBIGUOUS ACRONYM — at least two unrelated RAG papers.",
    url="https://arxiv.org/abs/2506.00789",
    data_license="UNKNOWN",
    commercial_use=False,
    has_retrieval_ground_truth=False,
    verified=False,
    notes=(
        "TWO DISTINCT PAPERS: (A) 'Retrieval-Aware Robustness Evaluation', "
        "arXiv:2506.00789, RARE-Set 527 docs / 48,295 questions, finance/"
        "econ/policy. (B) 'Redundancy-Aware Retrieval Evaluation Framework "
        "for High-Similarity Corpora', arXiv:2604.19047, introduces RedQA — "
        "a completely different paper. "
        "A search summary supplied github.com/LeiLiLab/RAR for (A): that "
        "URL is a hard 404, i.e. fabricated. Do not chase it. "
        "huggingface.co/datasets/Rabinovich/RARE does exist (39.2k rows, "
        "field `answer_chunk_ids` which WOULD be retrieval GT) but the "
        "uploader matches no listed author and no license is stated — "
        "provenance unconfirmed. Resolve before depending on it."
    ),
)

ALL: dict[str, BenchmarkInfo] = {
    b.name: b
    for b in (
        BEIR, MTEB, T2_RAGBENCH, MULTIHOP_RAG, RAGROUTER_BENCH,
        RAGAS, ARES, RGB, CRUD_RAG, RAG_X, MULTIDOCFUSION, RARE,
    )
}


def retrieval_benchmarks() -> dict[str, BenchmarkInfo]:
    return {k: v for k, v in ALL.items() if v.has_retrieval_ground_truth and v.verified}


def commercially_usable() -> dict[str, BenchmarkInfo]:
    return {k: v for k, v in retrieval_benchmarks().items() if v.commercial_use}
