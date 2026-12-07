import json

from chunking.fixed_size import FixedSizeChunker
from corpora.ugly.cuad.loader import chunk_corpus, load_cuad_documents, resolve_gold_span_to_chunk_ids
from retrieval_backend.archive.grounding_filter import GroundingFilteredRetriever
from retrieval_backend.dense import DenseRetriever


def main() -> None:
    questions = [json.loads(line) for line in open("corpora/ugly/cuad/questions.jsonl")]
    doc_ids_needed = {q["source_doc_id"] for q in questions}
    all_docs = load_cuad_documents()
    docs = {k: v for k, v in all_docs.items() if k in doc_ids_needed}

    dense = DenseRetriever()
    retriever = GroundingFilteredRetriever(base_retriever=dense, candidate_depth=10)

    hits_at_1 = 0
    hits_at_5 = 0
    for q in questions:
        doc_id = q["source_doc_id"]
        single_doc = {doc_id: docs[doc_id]}
        corpus, chunk_index = chunk_corpus(single_doc, FixedSizeChunker())
        gold_start, gold_end = q["gold_span"]
        valid_ids = set(resolve_gold_span_to_chunk_ids(chunk_index, doc_id, gold_start, gold_end))

        retriever.index(corpus)
        results = retriever.retrieve(q["question"], k=5)
        retrieved_ids = [r.chunk_id for r in results]

        rank1_hit = retrieved_ids[0] in valid_ids if retrieved_ids else False
        any_hit = any(cid in valid_ids for cid in retrieved_ids)
        hits_at_1 += int(rank1_hit)
        hits_at_5 += int(any_hit)

        status = "HIT@1" if rank1_hit else ("hit-lower" if any_hit else "MISS")
        print(f"{status:10} {q['question'][:60]}")

    n = len(questions)
    print()
    print(f"within-document rank@1 accuracy: {hits_at_1}/{n} = {hits_at_1/n:.1%}")
    print(f"within-document recall@5:        {hits_at_5}/{n} = {hits_at_5/n:.1%}")


if __name__ == "__main__":
    main()
