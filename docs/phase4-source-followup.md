# Source-scoped follow-up experiment

The evidence-use replay (75 tests passed) produced four accepted drafts,
but neither prompt answered the dependent other-owner question correctly.
Both chain replays cited only one required group. No completeness policy
adopted. See [measurements](../results/phase4/evidence-use-replay-student-summary.json).

Separate failure: earlier amended regulation investigations found recitals
rather than the operative replacement clause. ADR 007 proposes an agent-
controlled search within a discovered document. Optional --source-followup
adds search_source(reference, query, methods) to the adaptive agent only.
The reference must already have been returned in that run; canonical
source identity and offsets are checked before searching. BM25 and dense
rank the selected document's eligible chunks, not a postfiltered global
top-k. Graph paths must have every edge in that document; no implicit
global fallback. Agent chooses query, source and methods. Same reranker,
parent expansion, snapshot/cutoff, budgets, citation checks and unverified
draft status. No reindexing. No policy change beyond the tool description.
The feature addresses navigation, not owner-role comprehension.

Compare current code with and without the tool (4B only; graph preservation
fixes since the historic baseline make a fresh control preferable):

```bash
uv run --offline --frozen --group training --group ui --group ann python -m argus.investigation_model_benchmark \
  --model qwen3.5:4b --retrieval-mode adaptive \
  --output artifacts/model-comparison/investigator-4b-current-01.json
uv run --offline --frozen --group training --group ui --group ann python -m argus.investigation_model_benchmark \
  --model qwen3.5:4b --retrieval-mode adaptive --source-followup \
  --output artifacts/model-comparison/investigator-4b-source-followup-01.json
```

Record actual tool use, operative clause coverage, actual date and role
accuracy, complete citations, abstentions, latency and budget failures.
One run per case, repeated development questions, no independent semantic
score. If not used or not helpful, retain optional mode. Two fictional
tests authored, not executed by assistant. Next external finance NLI
transfer evaluation and frozen BMW questions remain necessary. No model
approved for publication.

Student results: both 7/8 drafts, 6/8 complete cited sets, 75% coverage; optional arm zero document follow-up calls, zero graph traversals. Keep off by default. See [results](../results/phase4/source-followup-student-summary.json). Continue [external verification transfer](phase4-climate-transfer.md).
