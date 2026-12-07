import json
import sys
from itertools import combinations

import numpy as np
from sentence_transformers import SentenceTransformer

CATEGORIES = ["Governing Law", "Termination For Convenience", "License Grant"]
MAX_SAMPLES_PER_CATEGORY = 50


def extract_excerpts(cuad_json_path: str) -> dict[str, list[str]]:
    data = json.load(open(cuad_json_path))
    excerpts: dict[str, list[str]] = {cat: [] for cat in CATEGORIES}
    for entry in data["data"]:
        for qa in entry["paragraphs"][0]["qas"]:
            cat = qa["id"].split("__")[-1]
            if cat in CATEGORIES and not qa["is_impossible"] and qa["answers"]:
                excerpts[cat].append(qa["answers"][0]["text"])
    return excerpts


def divergence_score(texts: list[str], model: SentenceTransformer) -> float:
    embeddings = model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
    sims = [
        float(np.dot(embeddings[i], embeddings[j]))
        for i, j in combinations(range(len(embeddings)), 2)
    ]
    avg_sim = sum(sims) / len(sims)
    return 1.0 - avg_sim


def main() -> None:
    cuad_json_path = sys.argv[1]
    excerpts = extract_excerpts(cuad_json_path)
    model = SentenceTransformer("BAAI/bge-small-en-v1.5")

    print(f"{'category':<32} {'n':>5} {'divergence':>10}")
    for cat in CATEGORIES:
        texts = excerpts[cat][:MAX_SAMPLES_PER_CATEGORY]
        if len(texts) < 2:
            print(f"{cat:<32} {len(texts):>5} {'n/a':>10}")
            continue
        score = divergence_score(texts, model)
        print(f"{cat:<32} {len(texts):>5} {score:>10.4f}")


if __name__ == "__main__":
    main()
