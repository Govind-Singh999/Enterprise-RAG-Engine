# Enterprise RAG Engine | BM25, Hybrid Lexical Retrieval & Evidence Verification

[Explore the public project directory](https://github.com/Govind-Singh999/AgentForge-AI/blob/main/PORTFOLIO.md)

**GOVIND AI LABS — Govind Singh Kushwah**
An inspectable retrieval and grounded extractive QA baseline for enterprise knowledge documents.

```mermaid
flowchart LR
 A[Local text files] --> B[Paragraph chunks]
 B --> C[BM25 lexical index]
 Q[Question] --> C
 C --> D[Ranked evidence]
 D --> E[Source-linked answer or abstention]
```

## Quick start
```sh
python rag.py examples/docs "What is the retention period for audit logs?"
python rag.py examples/docs "When do we launch a spacecraft?"
```
The baseline uses lexical BM25 retrieval and returns direct excerpts with paragraph references. No embeddings or LLM generation are implemented. The abstention threshold is uncalibrated. It reads local text files only. The examples are fictional policies. The original BM25 baseline remains available. The additive hybrid module below combines lexical and character-vector retrieval; neural embeddings and document-level permissions remain future work.

## Project status
AI-assisted educational portfolio prototype; synthetic examples only. Review and adapt before claiming expertise. Not production-ready. Python 3.10+, standard library only.
Run tests from this project folder: `python -m unittest discover -s tests -v`.

## Reproducible evaluation

The CLI returns evidence_found or insufficient_evidence, with filename, paragraph, excerpt and score for supporting evidence. Run the examples and supplied unit tests. Build a synthetic dataset of answerable and unanswerable questions; measure recall@k, evidence precision and abstention behavior. Record dataset version and commit. The loader reads top-level TXT files and skips symlinks, but does not enforce access controls. Use fictional or authorized documents; do not publish confidential knowledge bases. No fresh test run or measured accuracy is claimed here.

## Hybrid retrieval upgrade

`hybrid.py` combines BM25 with character-trigram count vectors scored by cosine similarity. Reciprocal rank fusion combines the rankings; a lexical coverage or vector similarity threshold filters weak evidence. It returns extractive answers with source filename, paragraph, exact excerpt and SHA-256 digest. Citation verification checks the stored text and digest, not semantic truth or entailment.

```mermaid
flowchart LR
 A[Local TXT documents] --> B[Paragraph chunks and features]
 B --> C[SQLite corpus]
 Q[Question] --> D[BM25 ranking]
 Q --> E[Character-trigram cosine]
 C --> D
 C --> E
 D --> F[Rank fusion and filtering]
 E --> F
 F --> G[Verify citations against corpus]
 G --> H[Extractive answer or abstain]
```

### Run locally

Python 3.10+, standard library only. Use fictional or authorized text.

```sh
python hybrid.py index.db index examples/docs
python hybrid.py index.db ask "retention period for audit logs"
python hybrid.py index.db evaluate examples/evaluation.json
python -m unittest discover -s tests -v
```

Index replaces the corpus transactionally and removes stale documents. Subsequent processes reopen the same SQLite database; character features and text persist, while BM25 statistics are rebuilt in memory per query. No network or paid API is required.

### Reproducible evaluation — 2026-12-09

Executed in a local Linux environment: 13/13 unit tests passed (4 existing, 9 new), 0 failures, 0.051 seconds. Original code, tests and corpus were matched against repository Git blob hashes. The uploaded hybrid module, new tests and evaluation dataset matched the local tested blob hashes.

| Metric | Synthetic evaluation result |
| --- | --- |
| Corpus | 2 documents, 4 paragraphs |
| Cases | 6 (4 answerable, 2 unanswerable) |
| Recall@3 | 1.0 |
| Unanswerable abstention rate | 1.0 |
| Citation integrity | 1.0 |

Tests cover exact and typo-tolerant retrieval, abstention, persistent reopening, altered citations, stale-corpus replacement, invalid input and evaluation. Results are from a tiny synthetic fixture, not a representative enterprise benchmark. Citation integrity measures exact source matching, not answer relevance or factual correctness. No business ROI or production accuracy claim is made.

### Limitations and next steps

This is a hybrid lexical, extractive retrieval prototype, not neural semantic search or an LLM-generated answer system. Thresholds are heuristic and uncalibrated. It scans the corpus in memory, so large-scale latency and capacity remain untested. No document-level authorization, encryption, PDF ingestion, adversarial-content filtering or external knowledge verification is provided. Stored text is plaintext; keep databases and private documents outside public repositories. Future work: embeddings, broader held-out evaluation, citation relevance, access control, and performance profiling.

The original `rag.py`, existing tests and corpus are unchanged. No proprietary OMEGA code is included.

### Portfolio regression fix — 2026-12-09

14/14 tests passed in a fresh local Linux / Python 3.13.5 run. The hybrid retriever now rejects Boolean search limits and non-integer or non-positive citation paragraph locators. No new neural retrieval or live LLM functionality is claimed.

## License and attribution

The original AI-assisted portfolio implementation maintained by GOVIND AI LABS (Govind Singh Kushwah) is distributed under the [MIT License](LICENSE). Copyright (c) 2026 Govind Singh Kushwah, to the extent copyright is held in the original material. This license does not relicense third-party components, model weights, external services, or separately licensed materials. The root license covers the original retrieval implementation, tests, and authored synthetic examples and documentation; no proprietary OMEGA material is included.

License added 2026-12-09 following the repository owner's request, review of available ownership metadata and commit history, and inspection of original source imports and notices. This provenance review is not an independent legal copyright determination. Preserve all applicable third-party notices.

## Related work

Local document retrieval, BM25 and character-trigram cosine search with citation integrity and abstention. This is an extractive baseline; neural embeddings and generative RAG remain future work. Explore related prototypes in the [GOVIND AI LABS portfolio](https://github.com/Govind-Singh999/AgentForge-AI/blob/main/PORTFOLIO.md).

## Contribution workflow

See [CONTRIBUTING.md](CONTRIBUTING.md) for focused improvements and reproducible synthetic regression tests.


## Retrieval quality benchmark

Independent AI-assisted offline evaluator: precision@k, recall@k, reciprocal rank@k, binary nDCG@k and unanswerable abstention. Macro ranking metrics use answerable cases only; precision divides by k. Input is explicit relevance judgments, not automatic truth labels. No retriever or neural model is bundled. The synthetic examples establish metric behavior, not enterprise accuracy.

```sh
python retrieval_eval.py examples/ranking-evaluation.json --k 2
python -m unittest discover -s tests -v
```

Research references: [FAISS](https://github.com/facebookresearch/faiss) (MIT), [Sentence Transformers](https://github.com/huggingface/sentence-transformers) (Apache-2.0) and [Qdrant](https://github.com/qdrant/qdrant) (Apache-2.0). Root licenses inspected; these are ecosystem references only, no upstream code, model or data bundled. The original utility follows this repository's existing MIT license.
