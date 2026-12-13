# Phase 3 relationship retrieval

ARGUS extracts named entities and candidate business relationships from a selected set of corpus documents. The development build uses a pinned CPU DistilBERT checkpoint for entity offsets and the local Ollama model for structured relation proposals. Python then checks for both participants and a narrow relationship cue in a short source passage. It preserves publication dates, explicit time text, polarity, direction and the original evidence ID. A returned path is a set of candidate assertions to inspect.

## Build and inspect the index

From the repository root, with the [BMW corpus](bmw-development-corpus.md) already indexed and local Ollama running:

```bash
uv run --frozen argus prepare-ner
uv run --offline --frozen argus graph-build --snapshot 32 --windows-per-document 1 \
  --document livent-bmw-agreement-2021 --document irma-livent-fenix-2022 \
  --document ganfeng-bmw --document minres-mt-marion --document salzgitter-bmw
```

The model download is about 261 MB of weights. This build selects one evidence window per listed document using relation cue matches. Its generation records the source snapshot, selected documents, model digests and aliases. Repeating a completed build with the same configuration reuses its generation. [Entity model and pinned files](https://huggingface.co/dslim/distilbert-NER/tree/dfa2838a127384aabb82ed7719e16dab84c42a2a)

```bash
uv run --offline --frozen argus graph-mentions --snapshot 32 \
  --document livent-bmw-agreement-2021

uv run --offline --frozen argus graph-search --snapshot 32 \
  --seed 'BMW Group' --target 'Mt Marion' --depth 2
```

Use `--generation` to replay a particular index at its source snapshot and `--as-of YYYY-MM-DD` to filter source publication dates. The result includes an excerpt for every edge. Ownership, operation and location edges identify direction. Agreement edges connect the parties without assigning their roles, so their traversal direction is `null`. An ownership disclosure about a mine can supply background on a party to the agreement. Shipment provenance requires its own source.

When a graph exists for the selected snapshot, `argus query` exposes `search_relationships` alongside the lexical, dense and evidence tools. The investigation trace names the graph generation it pinned. Try `uv run --offline --frozen argus query --question 'What is the evidence chain between BMW Group and Mt Marion?'`. Use `--no-graph` for a controlled comparison with the same investigator and text retrievers.

## Current scope

Entities are linked through [explicit aliases](../data/development-entity-aliases.json) or exact normalized names. An ambiguous seed returns the available names. DistilBERT was trained on general newswire entities. Facility boundaries and corporate aliases still need domain review. The date cutoff covers source publication. No inferred ownership or contract validity interval is applied.

This build covers selected windows. New source snapshots need a graph build before the investigator can use relationship retrieval on them. See the [fusion and reranking checks](phase3-retrieval.md) for comparisons with passage search. Reviewed extraction labels, topic classification and approximate-index evaluation are pending.

For full-window extraction and resumable incremental cache reuse, see [full graph experiment](phase3-full-graph.md). The selected-window mode remains reproducible.
