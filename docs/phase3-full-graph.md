# Full-corpus incremental graph experiment

The existing selected-window graph remains available. The new `--all-windows`
mode processes all active canonical evidence windows using the same pinned
DistilBERT NER and local structured relation extractor. It does not silently
truncate NER inputs, skip windows based on keywords, or treat candidate relations
as verified facts. Each successful window is stored in a derived cache keyed by
its immutable chunk ID and extraction configuration (model digest, NER
revision, prompt, aliases, extractor version). Failures remain explicit.

Use a bounded smoke run first:

```bash
uv run --offline --frozen --group ann --group ui argus graph-build \
  --snapshot 32 --all-windows --max-new-windows 10
```

A partial result is only cached extraction work: no graph generation is
published until all selected windows are processed. Resume with the identical
command or omit the limit for a complete run. The first full run may require
many local model calls. No passage embeddings are recomputed. Successful
window results survive interruption; a new snapshot reuses unchanged active
chunks under the same extraction configuration. Superseded chunks are not
included in the new generation. Older published generations remain readable.

A cache hit is not a new inference. Report reused/new/completed windows,
proposals, rejected candidates, deduplicated mentions/assertions, and elapsed
time. Relation proposals remain candidate assertions. The graph's atomic
publication is a separate transaction from ingestion; automatic publication
on every upload is not yet implemented. Independent entity, linking, and
relation annotation remains pending.

Test scope: the new fictional regression checks bounded partial work, resume,
cache reuse, no partial graph publication, source revisions, immutable previous
generation and model-digest invalidation. The assistant has not executed it.

## Student smoke runs and rejection diagnostics

31 tests passed in 1.46 s. Two batches cached 10 then 20 windows, reusing 10 on the second invocation. Cumulative mentions 141 then 251; proposals 4 then 5, all rejected. No generation published. See [measurements](../results/phase3/full-graph-smoke-student-summary.json). The first 20 windows are not a representative extraction sample. No recall/precision claims are justified.

New successful window results retain proposal-level grounding diagnostics, without changing acceptance rules or the cache key. Existing cache rows remain readable; their original rejected proposals were not stored. A read-only local diagnostic replays only rejected legacy windows with their cached NER mentions and explicitly distinguishes replay from original results:

```bash
uv run --offline --frozen --group ann --group ui python -m argus.graph_diagnostics \
  --snapshot 32 --output artifacts/graph-diagnostics/smoke-01.json
```

The full diagnostic contains local source excerpts; do not commit it. The terminal prints counts and reason categories. After inspection, resume extraction with the existing all-windows command; use the same config to reuse cached work. Keep the existing graph until complete extraction. The new diagnostic test has not yet been executed by the assistant.

## Student diagnostic outcome and continuation

32 tests passed in 2.20 s. Five legacy windows replayed; four proposals rejected and one window returned no proposal. The assistant's qualitative review of supplied excerpts found the four replay rejections defensible. This is not independent annotation, and the five original proposals remain unavailable. See [summary](../results/phase3/graph-diagnostics-student-summary.json). Keep the existing rules and configuration; additional relation types may be evaluated separately. Resume all-window extraction without the window limit to finish the 176 remaining windows, or use bounded batches. Preserve the existing published graph until the new generation is complete. If an inference fails, retain prior successful cache rows and report the failing window. Do not commit raw local excerpts.

## Student complete build

Generation 5 completed all 196 windows, reused 20, extracted 176, recorded 1707 mentions, 12 grounded candidate assertions, 60 proposals and 48 rejections. Final batch 333.399 s. Repeated build unchanged. BMW–Mt Marion found two paths with one entity sequence; BMW–Fenix unknown_entity. Compare generation 4 using explicit --generation 4 at snapshot 32. Do not silently combine generations. See [measurements](../results/phase3/full-graph-student-summary.json). Grounded counts are not extraction accuracy.

Correction after the student explicitly queried generation 4: Fenix returned unknown_entity in both generations 4 and 5. The missing path is a persistent coverage gap, not a demonstrated regression from full-window extraction. Preserve both generations; independent extraction review remains pending.
