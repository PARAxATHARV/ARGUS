# Evidence-use replay: development experiment

Continue from ADR 007 and the published-label BERT training. Climate tagging
remains optional; ANLI BERT and DeBERTa are diagnostics, not publication
authorities. Do not restart manual NLI labeling or redesign retrieval.

The observed omission of MinRes despite a relevant cited passage motivates
isolating answer generation. Reconstruct the latest observed source span for
every reference from an existing adaptive trace using the trace audit and
canonical source metadata at the original snapshot/cutoff. Use all such
spans, not expected evidence groups to choose excerpts. No new retrieval,
graph expansion or index update. The original report is retained only for
comparison, never sent to the model. The packet excludes graph tool metadata
and earlier versions of a reference, so it is not an exact replay of the
full agent dialogue. The character guard rejects oversized packets rather
than silently dropping passages; it does not prove exact model token fit.

Both arms run local Qwen3.5 4B, temperature zero, 6144 context, four model
calls, four tool calls, 90 seconds, same preloaded evidence packet and
existing Deep Agents submit_report tool with strict draft schema and
reference checks. No transport normalization, recovery or checkpoints.
Only the policy differs: baseline answer from supplied evidence versus
explicit semantic completeness check before submission. No reference
answers, required evidence terms, company-specific fixes or automatic
claim rewriting enter either prompt. Alternate arm order across cases.
A valid submission is still unverified.

```bash
git pull --ff-only
uv run --offline --frozen --group training --group ui --group ann pytest -q
uv run --offline --frozen --group training --group ui --group ann \
  python -m argus.evidence_use_replay \
  --benchmark artifacts/model-comparison/investigator-4b-adaptive-01.json \
  --case mt-marion-chain --case mt-marion-dependent \
  --output artifacts/model-comparison/evidence-use-4b-01.json
```

The benchmark above is the historical eight-case adaptive run, not the
new single live run described in ADR 007. Use the same historical packets
for both arms; Fenix can be added with --case fenix-dependent in a fresh
output. Model digest and packet/policy checksums, draft findings, gaps,
latency, tool events and cited group matches are saved. The output contains
local source text; do not commit it. The console prints draft findings.

## Semantic review protocol

Before interpreting the outputs, read the packet and question and list
the requested atomic facts, separately recording any unsupported or
unavailable qualifier. For each anonymized answer (hide arm names during
review when practical), mark each requested fact as correctly supported,
omitted, incorrect, or explicitly unresolved; flag unsupported extra
claims and wrong entity roles, dates, units, scope or modality. Check each
citation's actual support, not just its existence. Count supported requested
facts / answerable requested facts, unsupported claims / all claims,
and correct abstentions. A missing draft is a submission failure, not a
successful abstention. Compare original live draft descriptively, not as
a matched arm. Do not choose the completeness policy solely from these
two repeatedly used cases; confirm on fresh questions before integrating.
Independent BMW evaluation (at least 50 distinct frozen questions) remains
open. No automated semantic metric is claimed. Two fictional regression
tests authored; local tests and live replays have not been run by assistant.

Student result: 75 tests passed. Both arms accepted both drafts but each cited complete groups in only one case; neither answered the other-owner question. No completeness policy adopted. See [measurements](../results/phase4/evidence-use-replay-student-summary.json).
