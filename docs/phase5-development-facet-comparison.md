# Development facet comparison — handoff Steps 3/4/9

The first live checked lookup succeeded, see [measured result](../results/phase4/checked-livent-student-summary.json).
3 model calls, 3 tool calls, 21.879 s, 1 provisional entailment; no repair
or automatic publication. No new suite or complete Step 0 transcript
received. Keep the existing policy; do not promote on this case.

Freeze a small reviewed real development bank before running. Use the
existing frozen_review row contract plus split="development" and atom_id
on each claim. At least five cases covering exact, semantic, multi_hop,
temporal and abstention; aim for 30. Each reference has exact canonical
citations, sufficient alternative sets, gaps and conflicts. Keep familiar
regressions separate from new confirmation source families. The current
30-source corpus has already been exposed in development; new source
families and independent review remain required for the promotion gate.
No invented evidence, no final examiner gold, no new training labels.
The handoff Step 1 private test custodian works independently.

Use actual reviewed JSONL at artifacts/evaluation/development-reviewed.jsonl.
The current command validates declared review metadata and source
citations, not independent review authenticity or semantic distinctness.
No bank supplied yet.

```bash
git pull --ff-only
uv run --offline --frozen --group training --group ui --group ann pytest -q
BANK=artifacts/evaluation/development-reviewed.jsonl
LOCK=artifacts/evaluation/development-lock-01.json
uv run --offline --frozen --no-sync python -m argus.development_facet_eval freeze --bank "$BANK" --lock "$LOCK"
uv run --offline --frozen --no-sync python -m argus.development_facet_eval run --bank "$BANK" --lock "$LOCK" --arm baseline
uv run --offline --frozen --no-sync python -m argus.development_facet_eval run --bank "$BANK" --lock "$LOCK" --arm checked
uv run --offline --frozen --no-sync python -m argus.development_facet_eval grade-packets --bank "$BANK" --lock "$LOCK" --output artifacts/evaluation/development-grades-01.json
# After human semantic grading of every emitted claim:
uv run --offline --frozen --no-sync python -m argus.development_facet_eval score --bank "$BANK" --lock "$LOCK" --grades artifacts/evaluation/development-grades-01.json --output artifacts/evaluation/development-metrics-01.json
```

Grade packet file includes exact excerpts and draft claims without arm
names; fill reviewer, review_note, emitted judgment, linked gold atom IDs
and boolean semantic_citation_support. Keep local. Candidate evidence,
reranking, returned/read and final citations are separate coverage stages.
Missing telemetry is null. Primary metric is correct required facets with
sufficient citations. Incorrect/unsupported claims and timeouts are
separate. No automatic promotion. These are whole-system comparisons
(checked adds facet tools and NLI); not an isolated synthesis ablation.
The required same-packet and minimal-sufficient-packet diagnostic still
needs implementation and new reviewed cases. Full conflict, abstention
and retrieval ranking metrics, comprehensive configuration/population
lock, failure/resume support, and private final evaluator remain pending.
Two fictional unit tests authored, not run remotely.

Follow-up: [paired packet diagnostics](phase5-packet-diagnostics.md) implements the separate evidence-availability and same-packet synthesis comparisons. Actual reviewed development bank and local runs still pending.

New development source preparation: [Step 1 acquisition](phase1-fresh-development.md). Ten pending questions, three family groups. Do not freeze before actual source/semantic review; fresh confirmation families still needed.
