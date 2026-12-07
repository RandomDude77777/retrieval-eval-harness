<a id="readme-top"></a>

<div align="center">

<h3 align="center">retrieval-eval-harness</h3>

<p align="center">
  Point it at your documents and labelled questions. It tells you which RAG configuration to use, or tells you that your evidence can't decide yet and how many more labels it would take.
</p>

[![License: MIT][license-shield]][license-url]
[![Python 3.11+][python-shield]][python-url]

</div>

<details>
  <summary>Table of contents</summary>
  <ol>
    <li><a href="#about-the-project">About the project</a>
      <ul><li><a href="#built-with">Built with</a></li></ul>
    </li>
    <li><a href="#getting-started">Getting started</a>
      <ul>
        <li><a href="#prerequisites">Prerequisites</a></li>
        <li><a href="#installation">Installation</a></li>
      </ul>
    </li>
    <li><a href="#usage">Usage</a></li>
    <li><a href="#what-it-found">What it found</a></li>
    <li><a href="#project-layout">Project layout</a></li>
    <li><a href="#roadmap">Roadmap</a></li>
    <li><a href="#license">License</a></li>
    <li><a href="#acknowledgments">Acknowledgments</a></li>
  </ol>
</details>

## About the project

A RAG pipeline has six stages: chunk, index augmentation, query transform, retrieve, rerank and verify. Each stage has several choices, so the number of possible pipelines runs into the tens of thousands. Most tuning tools grid-search that space and report whichever configuration scored highest. With a few dozen test questions, the highest score is often noise.

This harness does four things instead:

1. It profiles the corpus without labels (document sizes, phrasing divergence) to see whether a search is worth running.
2. It removes configurations that cannot work before spending any budget. For example, a reranker given exactly *k* candidates returns the same *k* documents in a new order, so recall@k cannot change.
3. It runs every remaining candidate on a small random sample of questions, drops the ones that are clearly beaten (using Beta posteriors and successive elimination), and gives the survivors more questions.
4. It reports which components had a measurable effect, with a probability for each, and estimates how many labelled questions it would take to settle the ones it couldn't.

When the survivors can't be separated, it says so and refuses to name a winner.

None of the decision-making code calls an LLM. Nine of the components it can test (HyDE, CRAG, Self-RAG, RankGPT, multi-query, query rewriting, RAPTOR, contextual retrieval and doc2query) need an API key. Without one they are pruned from the search and the rest runs normally. With the same seed, labels and corpus you get the same answer, and every elimination is written to a log with the rule and the numbers behind it.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

### Built with

* Python 3.11+
* [sentence-transformers](https://www.sbert.net/) for dense retrieval and the cross-encoder
* [bm25s](https://github.com/xhluca/bm25s) for lexical retrieval
* NumPy and Matplotlib

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Getting started

### Prerequisites

* Python 3.11 or newer
* Around 1 GB of disk for the embedding models, which download from Hugging Face on first run

### Installation

1. Clone the repository
   ```sh
   git clone https://github.com/RandomDude77777/retrieval-eval-harness.git
   cd retrieval-eval-harness
   ```
2. Create a virtual environment and install
   ```sh
   python3 -m venv .venv && source .venv/bin/activate
   pip install -e .
   ```
3. Optional: copy `.env.example` to `.env` and add an `ANTHROPIC_API_KEY` if you want to test the LLM-backed components. Those calls are billed.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Usage

Start the interactive app:

```sh
python app.py
```

Put `.txt` or `.md` files in `corpus/documents/` and labelled questions in `corpus/questions.jsonl`. A label points at a character span in a source document rather than at a chunk, so one label works for every chunking method:

```json
{"question": "What is the governing law?",
 "source_doc_id": "acme_agreement",
 "gold_span": [1402, 1478]}
```

You need labelled questions. A pile of documents can't tell you which configuration is best, because "best" only means something against known correct answers. The app tells you whether you have enough.

To reproduce the published runs:

```sh
python -m corpora.ugly.cuad.fetch_cuad    # downloads the CUAD contracts (CC BY 4.0)
python -m search.run_config_search        # configuration search on CUAD
python -m search.run_t2_search            # configuration search on T2-RAGBench
python -m pytest tests/ -q                # 309 tests
```

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## What it found

Every number below comes from a run committed under `results/`.

**Document length predicted retrieval success better than retrieval method did.** On a CUAD baseline of 13 hand-labelled questions, recall@5 was 6/6 on short contracts, where the top 5 chunks cover 31 to 100% of the document, and 2/7 on long ones, where they cover 7 to 24%. The blended figure, 61.5%, mostly reflects which contract lengths happened to be sampled.

**36 labels were nowhere near enough.** The CUAD configuration search (`results/2026-09-07_cuad_config_search/REPORT.md`) evaluated 54 configurations. 8 of the 10 components it measured could not be told apart from leaving them out. Holding the observed effect sizes fixed, settling each one would take roughly 2,600 to 3,200 labelled questions.

**HyDE did not clearly help on contracts.** Its measured effect was −0.049 recall with P(helps) = 0.10 (`results/2026-09-07_cuad_hyde_sweep/REPORT.md`). That points the way predicted for a corpus whose questions are phrased differently from its text, but it falls short of the 0.95 bar the search uses to call a result.

**Successive elimination saved most of the compute.** On T2-RAGBench FinQA with 1,198 questions, the search spent 7,292 evaluations where brute force would have needed 28,752, which is 25.4% of the cost (`results/2026-09-07_t2_finqa/REPORT.md`).

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Project layout

```
app.py               interactive console app
corpus/              your documents and labels (gitignored)
pipeline/            the six-stage contract, validity rules and components
search/              profiler, search space, component screen, controller, cost model
optimizer/           Beta posteriors and successive elimination
report/              metric registry and report card
retrieval_backend/   dense, lexical, hybrid, late-interaction and SPLADE retrievers
chunking/            fixed, recursive, structure-aware, semantic and density-snap chunkers
benchmarks/          loaders for external benchmarks
corpora/             CUAD fetcher and the hand-written CUAD questions
results/             dated run outputs, never overwritten
```

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Roadmap

- [x] Dense, BM25 and hybrid (reciprocal rank fusion) retrievers
- [x] Validity pruning, successive elimination and per-component effect estimates
- [x] Interaction estimates, so a component that helps with one retriever and hurts with another isn't averaged away
- [ ] Fix a crash in the paired screen when a component's "without" partner was eliminated in an early rung
- [ ] BEIR loader (currently a stub)
- [ ] PDF ingestion
- [ ] Continuous integration

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## License

The code and the hand-written questions are released under the MIT License. See `LICENSE`.

The CUAD contracts are not included. `fetch_cuad` downloads them from the original source, under CC BY 4.0 (© The Atticus Project).

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Acknowledgments

* [CUAD](https://github.com/TheAtticusProject/cuad) (Hendrycks et al., 2021, [arXiv:2103.06268](https://arxiv.org/abs/2103.06268))
* [T2-RAGBench](https://huggingface.co/datasets/G4KMU/t2-ragbench)
* Reciprocal rank fusion: Cormack, Clarke and Büttcher, SIGIR 2009
* Top-two Thompson sampling: Russo, COLT 2016
* README structure adapted from [Best-README-Template](https://github.com/othneildrew/Best-README-Template)

<p align="right">(<a href="#readme-top">back to top</a>)</p>

[license-shield]: https://img.shields.io/badge/license-MIT-blue.svg
[license-url]: LICENSE
[python-shield]: https://img.shields.io/badge/python-3.11%2B-blue.svg
[python-url]: https://www.python.org/
