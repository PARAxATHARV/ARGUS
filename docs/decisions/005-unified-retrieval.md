# Unified hybrid graph-context retrieval (adopted design, validation pending)

Student decision: use one default evidence retrieval pipeline, not competing
agent-selected algorithms. Preserve individual lexical, dense, hybrid and graph
operations for research baselines. This is a retrieval service, not a fixed
investigation sequence: the agent decides what to investigate and how to
follow up. The original playbook's adaptive-query and evidence-dependent
requirements remain; the internal retrieval algorithm is now a bundled default.

Each unified call:
1. Retrieves up to 20 BM25 and 20 exact dense candidates from existing
   canonical chunks at the pinned snapshot/cutoff and optional format scope.
2. Resolves exact visible graph names or unambiguous aliases in the query;
   if none, uses names in up to three high-ranked passages. Bounded traversal
   proposes graph source passages (at most 12 candidates; depth <=3). Missing
   graph or paths are explicit. No graph edges are invented.
3. Combines rankings with existing RRF, then applies the pinned MiniLM
   cross-encoder to all candidate passages. Graph and text share the pool.
   If a complete explicit-endpoint candidate path fits three results,
   preserve the best path by mean reranker rank; otherwise select by learned
   ranking. This is a structural completeness policy, not verification.
4. Expands selected child passages within their stored page/section/CSV row
   parent using exact character offsets (up to 180 extra characters per side,
   targeting 1100 chars without cutting an original child). Deduplicate
   overlapping contexts, not every window in a long source span. Up to three
   hits; explicit paths may contain overlapping sources. This is a character
   bound, not a guarantee of Qwen token-context fit.
5. Returns original citations, source title/date/format, candidate
   relationships and only complete returned candidate paths. Trace records
   candidate counts, actual graph traversals and hits, reranking, parent
   expansions and elapsed time. The agent still decides semantic support.
   All reports remain unverified.

No ingestion, new embeddings, graph rebuild, new model, dependency or schema
change. The existing pinned embedding and reranking checkpoints must already
be available; no silent cloud or lexical-only fallback. Graph coverage gaps
(including Fenix) remain, and exact matching can miss unseen aliases. Format
scope constrains graph citations as well as text search. Missing graph is
reported, not treated as missing underlying evidence. RRF and reranker
scores are relevance, not factual confidence.

Default adaptive CLI and Streamlit use unified retrieval; explicit legacy
mode preserves the old adaptive tool-selection experiment. Existing
--enhanced-search/--rerank flags imply legacy unless incompatible explicit
unified mode is requested. Fixed and single-pass continue lexical baselines.
The benchmark defaults to legacy for reproducing earlier measurements; pass
--retrieval-mode unified for the new configuration.

Run only Qwen3.5:4b:
```bash
git pull --ff-only
uv run --offline --frozen --group ann --group ui pytest -q
ollama stop qwen3.5:9b
uv run --offline --frozen --group ann --group ui python -m argus.investigation_model_benchmark \
  --model qwen3.5:4b --retrieval-mode unified \
  --output artifacts/model-comparison/investigator-4b-unified-01.json
```
Same snapshot 32 / graph generation 5, eight development checks, context
6144 and original call/deadline budgets. Compare to the measured 4B legacy
and enhanced results, not 9B. Report actual internal stage use, cited
evidence coverage and semantic failures; do not infer accuracy from source
matches. Bundled architecture change, not isolated ablation. Repeated
development questions do not substitute for independent frozen evaluation.
Three fictional regression tests authored, not run by assistant.

**Superseded default:** see [ADR 006](006-agent-selected-retrieval.md). Always-all unified mode is retained only as a comparison baseline; the default agent explicitly chooses any subset of the three methods.
