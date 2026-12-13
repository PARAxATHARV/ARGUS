# Contextual alignment diagnostic

The contextual NLI student probe changed the co-ownership label from neutral
to entailment with publication metadata while the agreement claim stayed
neutral. Separate retrieval returned three raw contradiction labels, two
persisting with metadata. These are candidate conflicts, not verified ones.

This diagnostic takes the saved comparison and original trace, checks their
binding and checksums, and reopens every candidate citation in the pinned
corpus. It selects only passage-only or date/title entailment/contradiction
signals (other variants remain diagnostic). A bounded local structured Qwen
call per pair assesses entity, proposition/metric, period, geographic scope,
unit, modality and revision context. Quotes must exist verbatim in the
claim and reconstructed premise. Entity/proposition cannot be not_applicable.
Python rejects invalid quotes and routes different, unresolved, stable
contradiction and contextual support candidates separately. Opposite values
or polarity alone do not imply different propositions. This is learned
alignment, not independently verified normalization; no arbitrary similarity
threshold or domain-specific answer is used. It does not yet do numeric
comparison or determine whether an asserted revision supersedes another.

```bash
uv run --offline --frozen --group ann --group ui python -m argus.alignment \
  --trace artifacts/investigations/investigation-9d3d1243b3384c42ab72ed75444e828c.jsonl \
  --comparison artifacts/claim-ledgers/mt-marion-context-01.json \
  --output artifacts/claim-ledgers/mt-marion-alignment-01.json
```

Expected selection: four pairs on the supplied comparison (one cited
contextual entailment, three raw contradictions). No specific alignment
verdict is promised. The output shows each dimension and its quoted evidence.
A malformed response or inference error is recorded as alignment_failed,
not a fact or a conflict. The limit defaults to 12 pairs, at most 20.
Source excerpts remain local. The reviewer uses the same local Qwen family
as the investigator, but no generator verdict; independence of errors is
not established. The comparison file is a local diagnostic, not authenticated
trusted state. All results remain withheld even with aligned labels.

Three new fictional tests are authored, not executed by the assistant.
Independent reference annotations, normalized numeric/date comparisons,
multi-premise support and the trusted publication gate remain pending.

## Student free-quote alignment result and indexed comparison

39 tests passed in 2.08 s. All four real pairs failed quote checks (13 invalid axes); no claim promoted. See [measurements](../results/phase4/alignment-student-summary.json). The model generated ellipses, missing or misplaced quotations, and confused publication and event dates. Do not weaken the gate. The optional indexed mode asks the same local model for IDs of deterministic exact text segments instead of copying text. Python resolves IDs on the appropriate side, preserves offsets, rejects unknown or missing IDs for same/different, and requires empty IDs for unknown/not_applicable. Existing NLI signals and routing remain unchanged. The granularity of a segment may be too coarse to establish a specific qualifier; valid IDs prove provenance only, not meaning. This is a development ablation with changed representation and prompt, not isolated causal evidence or independent evaluation. All outputs remain withheld.

```bash
uv run --offline --frozen --group ann --group ui python -m argus.alignment \
  --trace artifacts/investigations/investigation-9d3d1243b3384c42ab72ed75444e828c.jsonl \
  --comparison artifacts/claim-ledgers/mt-marion-context-01.json \
  --indexed-spans \
  --output artifacts/claim-ledgers/mt-marion-alignment-indexed-01.json
```

Compare validity and semantic suitability of each selected segment with the prior free-quote output. Do not claim improved accuracy merely because IDs resolve. Three fictional tests authored, not executed by the assistant. Keep the raw local output out of GitHub.

Student-directed change: prioritize the matched [4B/9B capability benchmark](phase4-model-capability.md) on the original free-quote task before selecting the indexed variant. Valid output is not semantic accuracy. No production default change.
