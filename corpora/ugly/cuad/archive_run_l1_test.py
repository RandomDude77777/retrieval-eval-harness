from pathlib import Path

from chunking.fixed_size import FixedSizeChunker
from corpora.ugly.cuad.loader import chunk_corpus, load_cuad_documents
from corpora.ugly.cuad.run_baseline import load_queries, summarize
from eval.runner import run as run_arm
from retrieval_backend.archive.l1_scoped import L1ScopedRetriever
from retrieval_backend.dense import DenseRetriever


def main() -> None:
    docs = load_cuad_documents()
    corpus, chunk_index = chunk_corpus(docs, FixedSizeChunker())
    print(f"{len(docs)} docs -> {len(corpus)} chunks")

    queries = load_queries(chunk_index)
    print(f"{len(queries)} queries ready")

    retriever = L1ScopedRetriever(base_retriever=DenseRetriever())
    csv_path = run_arm(
        retriever=retriever,
        arm_name="l1_scoped_dense",
        corpus_name="cuad",
        corpus=corpus,
        queries=queries,
        k=5,
        results_root=Path("results"),
    )
    summary = summarize(csv_path)
    print("l1_scoped_dense:", summary)


if __name__ == "__main__":
    main()
