# Paired packet diagnostics (development only)

The live Mt Marion repair completed in 71.987 s, seven model and seven tool
calls, with two proposals and four NLI pairs. The model chose to expand E3
from offsets 0–1095 to 0–1365 after neutral feedback. Draft checksum remained
unchanged; both rounds were neutral/entailment. See [measurements](../results/phase4/checked-mt-marion-repair-student-summary.json).
The transcript begins mid-run and omits the actual claims. Do not infer
correct co-owner selection, semantic repair or independent dependency proof.
The second query did not explicitly contain the discovered supplier name.
Both facet dependency lists were empty. No suite output in this upload.

Step 3 first milestone calls for two distinct comparisons. Freeze a real
reviewed development bank with diagnostic_packet as an additional field on
selected answerable/partial cases. The reviewer supplies the exact canonical
citations needed for each atom, using the same citation schema as
evidence_sets. The tool verifies set sufficiency and rejects individually
redundant excerpts; human review establishes meaning. Include fresh
supplier and temporal families. Do not use any private examiner questions.

After the baseline arm in [development comparison](phase5-development-facet-comparison.md):
```bash
BANK=artifacts/evaluation/development-reviewed.jsonl
LOCK=artifacts/evaluation/development-lock-01.json
uv run --offline --frozen --no-sync python -m argus.packet_diagnostics \
  --bank "$BANK" --lock "$LOCK" \
  --case REVIEWED_CASE_ID \
  --output artifacts/evaluation/packet-diagnostics-01
```
Replace REVIEWED_CASE_ID with an actual frozen development ID. Repeat --case
for other reviewed cases. All distinct returned and read versions from the
baseline are reconstructed at the same snapshot and cutoff, in first-seen
order. No internal candidates and no gold answer text are sent. Compare
production/direct versus minimal/direct to diagnose missing evidence; then
production/direct versus production/structured to test synthesis policy
alone. Both use the same generator, checked schema, provisional NLI, one
repair opportunity and original limits; no search or read in any arm.
Structured policy asks for revisable facet dependencies and role/qualifier
binding, not deterministic answer substitutions or new training. The
reviewed packet is deliberately a diagnostic intervention, not an
end-to-end retrieval result. Arm order rotates by case. Save complete
output and blind grade packets; use argus.facet_scoring with the respective
gold row, full output and one completed grade packet for semantic review.
Do not interpret NLI or coverage alone as factual accuracy.

Limitations: exact source excerpts, not full original dialogue/graph
metadata; inclusion minimality not shortest tokens; 12000 character guard
is not exact model token accounting, oversize arms are recorded not
silently trimmed. All arms remain provisional. No live policy change or
promotion. Two new fixture tests authored, not run remotely. The reviewed
development bank, fresh source families, independent test custodian and
original exam PDF remain missing; final evaluator and contextual support
policy are not complete.
