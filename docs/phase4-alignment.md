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
