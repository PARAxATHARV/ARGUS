# 004 — Retain exact semantic search as the production default

**Status:** Accepted for the current 196-window development corpus; revisit at larger scale. 2026-12-13.

## Context and alternatives
The playbook requires comparison of exact NumPy cosine against Chroma HNSW on identical vectors. Approximate indexing may benefit larger populations; it adds index construction, storage and dependency overhead. The benchmark uses snapshot 32, six development cases, five repeats, k=5, candidate depth 20 and the existing normalized MiniLM vectors.

## Evidence
Student Mac terminal transcript: 26 tests passed. ANN Recall@5 1.0 across 30 samples; both methods 3/6 complete sets and 50% mean coverage. Median search 0.0331465 ms exact vs 0.277813 ms Chroma; p95 0.0490266 vs 0.4225189 ms. See [aggregate results](../../results/ann/snapshot32-student-summary-2026-12-13.json) and [methodology](../phase3-ann.md).

## Decision
Keep exact retrieval as the live default. Keep Chroma optional and experimental; do not add ANN to the investigation tools merely because it exists. Reconsider after a larger-corpus controlled experiment.

## Limits and follow-up
Six development cases are not independently reviewed frozen evaluation. Timings exclude query encoding and candidate loading, storage accounting differs, RSS is combined process peak, and Chroma may have buffered exact-search components. The snapshot update validates membership and stable SQLite vectors, not independent Chroma vector checksums or durable transactional publication. Raw report not inspected by assistant. No claim about asymptotic performance or universal superiority. Dependency lock must be committed from the student's Mac before merge.
