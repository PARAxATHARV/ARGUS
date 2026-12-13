# Phase 3 exact versus approximate vector search (student development run recorded)

This experimental command compares the existing NumPy dot-product baseline with
a local Chroma 1.5.9 HNSW index. It does not change agent tools or the corpus.
SQLite stays authoritative. Each index is a fresh, disposable derivative of a
pinned snapshot and its publication cutoff, using the same stable chunk IDs and
normalized stored float32 vectors. Only the six development questions are used;
do not pass frozen questions or labels.

The local interrupted Codex session added an optional dependency group
`ann = ["chromadb==1.5.9"]` and updated its uv.lock. Those two files must be
validated and committed from the student's checkout; this branch intentionally
does not overwrite either file.

## Run on the Mac

```bash
uv lock --check
uv sync --frozen --group ann
uv run --offline --frozen --group ann pytest -q
uv run --offline --frozen --group ann python -m argus.ann_benchmark \
  --snapshot 32 --previous-snapshot 7 --top-k 5 --candidate-k 20 --repeats 5
```

The optional integration test must actually run (not skip) for acceptance.
The command uses the existing MiniLM cache, with no passage re-embedding,
no default Chroma embedding model, and no server/cloud client. Run with
network disconnected after dependencies and models are ready.

Each run writes a fresh local directory under artifacts/ann with the index
files and results.json. Report both exact-neighbor overlap at raw chunk top-k
and candidate depth, separately from development evidence-group coverage after
deduplicating by evidence span. Identical scores may have different tied orders;
the exact reference uses ascending chunk ID. Empty exact populations have
undefined ANN recall. Do not equate development term matching with independently
reviewed gold labels.

The exact population load, Chroma creation/insertion and incremental change from
snapshot 7 to 32 are timed. Query encoding is measured once per question; search
timings use the same precomputed vector and preloaded exact matrix and ANN index.
The first repeat is a first call, not a controlled cold-cache measurement.
The report includes raw vector bytes and Chroma directory bytes (including
SQLite/WAL overhead, not equal storage representations), plus whole-process
peak RSS, not isolated backend memory. The update comparison times a full exact
matrix reload versus Chroma delta insert/delete; it is not a full ingestion
benchmark. Isolated memory, controlled cold runs and full pipeline timing
remain outstanding.

The HNSW configuration uses cosine, M=16, construction/search ef=100, one
thread, batch size 4 and sync threshold 10, to avoid the default large
buffer/flush settings for this small pilot. Chroma may still use a buffered
exact component or internal implementation choices; high recall on 196
windows does not prove that approximate indexing helps at larger scales.
Confirm the effective Chroma behavior before treating this as the final
resource experiment. See [configuration](https://cookbook.chromadb.dev/core/configuration/)
and [collections](https://cookbook.chromadb.dev/core/collections/).

## Acceptance

- Locked environment resolves the exact package and the real Chroma test passes.
- Candidate sets and stored vectors match, including date-filtered revisions.
- All development checks return measurable timings and overlap/relevance results.
- Snapshot update retains old immutable vector IDs and matches the new population.
- Record actual output, hardware, limitations, and decision in project status.
- Keep exact search as production default until evidence supports a change.

The student executed the benchmark on 2026-12-13. See the observations below. This does not close Phase 3
or earlier partial Phase 2 checks. Production incremental ANN publication,
independent annotation and remaining resource experiments are separate work.

## Observed development results (2026-12-13)

The student supplied a terminal transcript: Chroma 1.5.9, lock check resolved 179 packages, 26 tests passed in 2.41 seconds. The aggregate numbers are transcribed in [results](../results/ann/snapshot32-student-summary-2026-12-13.json); the raw report remains local and was not inspected by the assistant. The exact median search was 0.0331465 ms and HNSW 0.277813 ms; both returned 3/6 complete evidence sets and 50% average evidence-group coverage. ANN Recall@5 was 1.0 across 30 samples. The exact baseline remains the default (see [ADR 004](decisions/004-exact-search-default.md)). The lock changes must still be committed. Use `uv sync --frozen --group ann --group ui` to retain Streamlit alongside the ANN group. The raw report should be retained locally; no private data, model cache or corpus database should be committed.
