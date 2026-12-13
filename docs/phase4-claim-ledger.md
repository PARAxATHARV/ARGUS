# Phase 4 claim-assessment ledger — initial implementation

Use the existing pinned local NLI checker independently of the investigator.
The optional `--ledger-output` mode reads one accepted trace, binds the record
to its SHA-256, run ID and source snapshot, reopens each citation and validates
its canonical metadata, hashes and exact offsets. Each claim receives an ID
and provisional passage-level NLI assessment. An exclusive-create JSON file
and content checksum protect against accidental overwrite or alteration;
this is not cryptographic authentication or a tamper-proof store. Caller-
supplied traces are not authenticated; the corpus is authoritative for citations.

No claim is approved for publication: even textual support is marked
withheld_pending_contextual_verification. This is intentionally a first
ledger step, not the completed trusted publication gate. Contextual
alignment, independent evidence search, contradiction assessment, composite
support, verified structured rendering and held-out verification metrics
are still pending. No new model or dependency is required.

```bash
uv run --offline --frozen --group ann --group ui argus check-draft \
  --trace artifacts/investigations/investigation-9d3d1243b3384c42ab72ed75444e828c.jsonl \
  --ledger-output artifacts/claim-ledgers/mt-marion-01.json
```

This uses an earlier full-corpus development trace. Inspect whether NLI
distinguishes the incomplete Australian-origin qualifier from the supported
co-ownership statement. The model may be wrong; record the actual output
and compare against the original evidence. Do not commit raw local traces
or ledgers containing source excerpts. If the checkpoint is not present,
the existing prepare-verifier command prepares it once. The two new tests
use fictional evidence and an injected judge; real model evaluation remains
separate. No tests were executed by the assistant.

## Student execution

34 tests passed in 2.13 s. Both Mt Marion claims received neutral/insufficient evidence, and both remained withheld. The second may be a false rejection because publication metadata is absent from the model premise; this is a hypothesis, not a measured cause. See [results](../results/phase4/claim-ledger-student-summary.json) and [contextual diagnostic](phase4-context-verification.md).
