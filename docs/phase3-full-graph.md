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
