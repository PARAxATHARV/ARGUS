# Enhanced adaptive retrieval — development experiment

Both installed model variants achieved identical cited evidence coverage (4/8
complete, 56.25% mean). The 9B draft avoided the historical Livent/Arcadium
mix-up on the Fenix chain, but had one deadline and ran 68.7% longer overall.
Do not declare a universal winner. Retain the existing 4B default and 9B as
a development candidate. See [measurements](../results/phase4/investigator-model-student-summary.json).

The investigator previously exposed BM25 and dense search, each returning
two windows, but did not expose the already implemented reciprocal rank
fusion (RRF). New optional --enhanced-search exposes search_hybrid, allowing
the model to combine both rankings and optionally restrict the eligible
canonical source format (PDF, HTML, CSV). The existing index, candidate depth
20 and RRF rank constant are reused, with at most two distinct evidence
spans returned per call. Format scope is applied before ranking, with BM25
document frequencies computed on the scoped eligible population, not by
post-filtering a global top-k. No document IDs, case labels or answers are
injected. The agent chooses if/when to use the tool. A scoped search includes
canonical sources of that format; duplicate aliases with other formats are
not separately indexed. No change to snapshot, cutoff, citation checks,
tool/model budgets or unverified report status. Additional title/format
metadata and generic revision guidance are included in this experimental
mode. This is a bundled capability comparison, not an isolated RRF ablation.
It may increase internal retrieval work and context use; measure outcomes
and costs. Existing baseline remains available.

Run the same eight-case comparison initially on 4B (efficient baseline)
and then optionally 9B with the same enhanced configuration:

```bash
ollama stop qwen3.5:9b
uv run --offline --frozen --group ann --group ui python -m argus.investigation_model_benchmark \
  --model qwen3.5:4b --enhanced-search \
  --output artifacts/model-comparison/investigator-4b-hybrid-01.json
```

Check whether the agent actually invokes hybrid or format scope; inspect
semantic correctness of dated provisions, CSV citations and multi-hop
premises, alongside evidence coverage and latency. Citation integrity does
not certify support. Do not select based on these repeatedly used cases
alone. Raw traces stay local. New fictional tests not executed by assistant.
The next major research component is reviewed domain NLI training data and
actual transformer fine-tuning, not further output-format patches.

Student results: 48 tests passed; enhanced 4B 5/8 complete, 68.75% coverage, zero successful hybrid searches; enhanced 9B 4/8, 56.25%, one hybrid call and two deadlines. Improvement cannot be attributed to RRF. Keep optional, preserve failures, move to [NLI fine-tuning](phase4-nli-training.md). See [measurements](../results/phase4/enhanced-retrieval-student-summary.json).
