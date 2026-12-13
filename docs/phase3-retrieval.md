# Phase 3 retrieval fusion and reranking

ARGUS can combine BM25 and exact dense rankings with reciprocal rank fusion. Each evidence window gets the sum of `1 / (60 + rank)` across the lists containing it. Ranks start at 1. The default candidate depth is 20 windows per method. The starting constant of 60 comes from the original RRF paper. [Cormack, Clarke and Büttcher](https://cormack.uwaterloo.ca/cormack/cormacksigir09-rrf.pdf)

The optional cross-encoder scores the query and each candidate window together using the pinned MS MARCO MiniLM L6 checkpoint on CPU. It preserves the original ranks and chooses the highest-ranked window for each canonical evidence span after scoring. Oversize pairs keep their input order after scored pairs. The output shows each selected passage’s source and offsets, and relevance logits express ordering. [Pinned model files](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2/tree/233902d25c440f23af6f7d6e94d2946bac0bee0a)

## Run a comparison

From the ARGUS checkout, with the BMW corpus and MiniLM embeddings ready:

```bash
uv run --frozen argus prepare-reranker
uv run --offline --frozen argus compare \
  --db artifacts/bmw-development/corpus.sqlite3 --snapshot 32 \
  --strategies bm25,dense,rrf,rerank --top-k 5 --candidate-k 20 \
  --question 'Which company announced a multi-year lithium supply agreement with BMW Group in February 2021?'
```

The checkpoint adds about 91 MB of weights. RRF runs with the existing lexical and dense indexes. Use `--rerank` with `argus query` to expose `rerank_evidence` to the investigator after preparing the checkpoint. That tool orders only references already available to the run, including references from graph paths. Each reference remains inspectable and citeable.

## Reproduce the development checks

```bash
uv run --offline --frozen argus retrieval-checks --snapshot 32 --top-k 5 --candidate-k 20
```

The [six development cases](../data/development-retrieval-checks.jsonl) match expected document IDs and answer-bearing terms in the same ranked excerpt. The experiment lets each method consider 20 windows per input retriever and keeps up to five distinct evidence spans per result. A case is complete only if the results cover all its required evidence groups. Ordinary `compare` keeps the BM25 and dense window rankings for inspection.

| Method | Complete cases | Mean evidence-group coverage |
|---|---:|---:|
| BM25 | 2 of 6 | 41.7% |
| Exact MiniLM | 3 of 6 | 50.0% |
| RRF | 4 of 6 | 75.0% |
| RRF with cross-encoder | 4 of 6 | 75.0% |

The reranker moved the Livent announcement from second to first and the USGS CSV evidence from third to second. For the amended battery date, the answer-bearing excerpt was tenth after fusion and seventh after reranking before evidence deduplication, outside the final five. For the Mt Marion chain, neither input retriever brought the agreement into its top 20. The [relationship pilot](phase3-relationships.md) retrieved both sources for that question through graph search. These checks guide development. Independent relevance judgments and frozen evaluation are pending.
