# Reviewed handoff — first implementation slice (2026-12-14)

Starting SHA 76f1334f0d7fc144f3472c8c678d822b71293dbc800e6eed79191e0f9fb7a620,
branch phase2/partial-checkpoints verified remotely. Student supplied reviewed
handoff dated 14 December. Original NLP_Examination_WS2026.pdf not supplied
in this conversation; course compliance cannot be independently certified.
Follow handoff order and keep all open gates. No changes to retrieval choice,
models, training or default CLI legacy draft behavior. UI offers checked mode.

Step 0: reproduce locally exactly as handoff, retaining snapshot and graph.
Step 1: student coordinates independent test custodian. Separate private DB,
source families, gold and questions; no private data in development or Git.
Existing frozen_review is not a full final evaluator. Fresh development and
held-out source acquisition and family audit remain pending.
Steps 3/4/9 first milestone: candidate span IDs/offsets before/after reranking,
development facet scorer with reviewer judgments, and a live checked mode.
The checked tool uses linked atomic proposals and a revisable facet list,
original span validation, snapshot copies of draft passages and bounded
DeBERTa checks. Same model/tool/deadline limits, one repair opportunity;
no legacy recovery in checked mode. No answer-specific routing.
NLI is provisional, not validated contextual verification. All factual
release withheld under policy provisional-no-release-v1; the terminal checked
report explicitly abstains and retains diagnostics. This is the first slice,
not completion of the handoff's checked policy. Claim dependency IDs,
contextual comparator/counterevidence, joint support and validated operating
point remain to implement, as do repeated-evidence closure, trace binding
and full final evaluator/metrics. No claim of semantic gain yet.

Local commands:
```bash
git pull --ff-only
uv run --offline --frozen --group training --group ui --group ann pytest -q
uv run --offline --frozen --no-sync argus query --db artifacts/bmw-development/corpus.sqlite3 \
  --snapshot 32 --graph-generation 5 --checked \
  --question 'What did Livent agree to supply BMW in February 2021?'
```

The first query exercises the live assessment, not approved fact release.
For the development scorer supply one JSON object per file: gold has id,
question, as_of, claims with atom_id, claim, evidence_sets (canonical
citation lists per alternative). Result is full query JSON (without
changes after grading); grade has case_id, output_sha256 (canonical digest
from claim_ledger), reviewer, review_note, emitted list of index (zero-based),
judgment (correct/incorrect/unsupported), atom_ids and boolean
semantic_citation_support. Review every emitted finding. The scorer
reports exact evidence-set containment separately from semantic correctness.
No gold goes into agent input. The first scorer measures provisional
candidate quality, not released facts; full retrieval ranking, abstention,
conflict, independent verification and aggregate paired scoring still due.
Three fictional tests authored, not executed remotely. Real development
bank, paired runs, live follow-up/repair evidence, baseline reproduction,
private reviewer sign-off and exam PDF remain open. No bypass or promotion.

Measured first live query: [result](../../results/phase4/checked-livent-student-summary.json). Direct lookup worked, publication withheld; no repair demonstrated. [Development comparison workflow](../phase5-development-facet-comparison.md) adds staged coverage and paired candidate scoring. Fresh reviewed development bank and diagnostic comparisons remain open.
