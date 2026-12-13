# ADR 006 — Agent-selected contextual retrieval

Supersedes ADR 005's default always-all retrieval decision. The student
identified a conflict with master playbook Requirement B: the agent must
select or combine lexical, semantic and graph approaches. Merely choosing
follow-up query text is insufficient. The original exam PDF has not been
independently checked by the assistant; the repository playbook explicitly
requires this behavior.

The shared retrieval service remains. The default CLI/UI adaptive investigator
now exposes search_evidence(query, methods, source_format=None), with a
required nonempty list of distinct methods from bm25, dense, graph. All seven
nonempty subsets are available; no default method list, automatic all-method
fallback or question-specific routing. The chosen subset alone executes.
Graph-only uses names in the query; a missing graph or unknown entity is
reported, never replaced with an implicit text search. When combined with
text retrieval, graph may use entity names from those results. All modes
share citation integrity, learned reranking and exact bounded parent context.
The agent can change its method choice, query and source scope after observing
evidence. Repeated-query detection includes the canonical selected subset.

The prior always-all mode remains available as --retrieval-mode unified;
legacy individual tool experiments also remain reproducible. These are
comparison configurations, not the default examination investigator.
The benchmark records per-case and aggregate requested method combinations,
executed methods, graph traversals and returned paths, citation coverage,
latency and failures. Requested graph with no available index is not counted
as executed. Graph execution alone does not demonstrate useful graph evidence.
Two additional fictional tests cover all subsets and required model selection.
No local inference or tests executed by assistant.

Validate with 4B only:
```bash
git pull --ff-only
uv run --offline --frozen --group ann --group ui pytest -q
uv run --offline --frozen --group ann --group ui python -m argus.investigation_model_benchmark \
  --model qwen3.5:4b --retrieval-mode adaptive \
  --output artifacts/model-comparison/investigator-4b-adaptive-01.json
```

Inspect whether the model actually chooses distinct methods and combinations
in real investigations. Compare the always-all baseline with the same model
and limits if needed later. Passing software tests proves available control,
not intelligent strategy choice. No reindexing or new model. Publication
remains unverified. Independent examination and held-out evaluation pending.
