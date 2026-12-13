# Draft transport experiment

Audit: 87.5% retrieved versus 62.5% cited coverage. Both dependent cases
retrieved all expected groups; Fenix repeated searches, Mt Marion made six
string-array submission errors and apparently confused the joint owner.
The amended regulation operative text was absent from returned excerpts.
See [measurements](../results/phase4/adaptive-retrieval-trace-audit-student-summary.json).

Optional --decode-submission-arrays decodes exactly one JSON array layer
for findings or gaps, rejects duplicate keys, nonstandard JSON constants,
oversized values and schema violations, then uses the original strict
DraftInput and reference gate. No semantic correction, retrieval changes,
automatic stopping, or publication. Valid ordinary calls use the original
handler. The previous last-call recovery behavior remains unchanged.
A decoded draft may still be factually wrong.

```bash
uv run --offline --frozen --group ann --group ui python -m argus.investigation_model_benchmark \
  --model qwen3.5:4b --retrieval-mode adaptive --decode-submission-arrays \
  --output artifacts/model-comparison/investigator-4b-adaptive-transport-01.json
```

Compare actual claim correctness and decoded submissions, not just coverage.
Single-run variability is a confound. Tests authored, not executed by assistant.
Then resume [NLI training](phase4-nli-training.md); do not repeatedly tune
against the same development cases. Independent review remains required.

Student result: 69 tests passed; transport run 6/8 accepted, 62.5% coverage, seven tool errors and zero decoded submissions. No improvement demonstrated, flag remains optional/off. New exact failure details not inspected. See [results](../results/phase4/nli-smoke-student-summary.json).
