# Optional investigation checkpoint experiment

This is a Phase 2 development diagnostic, not a verification gate. It is
disabled by default and enabled for the adaptive CLI investigator with
`--checkpoints`. The two typed tools let the model save an atomic candidate
with already visible citations, or withdraw it. They consume the existing
tool budget. A final accepted draft supersedes candidates. No retrieval order
is prescribed.

On an unsuccessful bounded stop, the CLI and saved trace may include a
separate `checkpoint_diagnostics` object explicitly labeled
`unverified_candidates_not_an_answer`. The normal report stays null and the
CLI exit status stays unsuccessful. The UI and independent claim checker
remain unchanged. Candidates may be wrong even when citations exist. Do not
score them as answers or supported claims. Unexpected runtime failures do
not emit these diagnostics.

## Acceptance checks

Run the regression suite and local Phase 0 tests. Then compare the same
development question with checkpoints off and on, using identical corpus,
model, context and budget. Repeat the comparison on a separately prepared
bridge-removal corpus. Inspect actual traces and check the original evidence
for each candidate. A checkpoint is not sufficient to pass the Phase 2 gate.
Retaining supported facts, withholding missing conclusions and distinguishing
runtime failures remain mandatory. No frozen questions are used.

No new tests or live runs have been executed by the assistant.

## Student full-corpus probe

The student ran 28 regression tests and all six Phase 0 fixture cases successfully. The native JSON Schema probe still failed. On snapshot 32, the baseline accepted a two-finding draft in 14.461 s (three model/tool calls). The enabled run accepted the same draft in 19.334 s (four model/tool calls) after one malformed submission. Neither called save_finding or withdraw_finding. No live failure-path recovery was observed. Both second queries omit the discovered supplier name. The first excerpt does not itself support Australian origin; the other cited excerpt explicitly states joint ownership and its date is metadata. See [aggregate transcript summary](../results/phase2/checkpoints-full-corpus-student-summary.json). Keep the optional mode off by default. For the next matched control, disable graph in both full and removal runs so a missing derived graph does not confound the comparison. Review candidate source equivalence and exact support before interpreting results.

## Matched text-only removal runs

The student supplied four successful draft traces with graph disabled. Full baseline 19.048 s; full checkpoint mode 20.710 s. Removal baseline 45.746 s; removal checkpoint mode 47.775 s. Both removal runs used six searches, then recovered a malformed submission, dropped one finding and kept the Ganfeng finding with a generic gap. Neither asserted the missing co-owner. None of the four runs saved a checkpoint. Full baseline used the discovered supplier name in its second query; enabled full run did not. The first excerpt still does not establish Australian origin. The full baseline header is truncated in the transcript. See [aggregate results](../results/phase2/checkpoints-removal-student-summary.json).

Decision: leave checkpoints disabled by default. No live benefit has been demonstrated. A single removal example is not independently reviewed or sufficient to close Phase 2. A read-only audit module now compares active document hashes, extraction settings, chunk text and vector bytes; it does not establish absence of equivalent semantic evidence. Run it before scoring the removal experiment:

```bash
uv run --offline --frozen --group ann --group ui python -m argus.control_audit \\
  --full-snapshot 32 --control-db "$control_db" --control-snapshot 29 \\
  --exclude minres-mt-marion
```

Review alternative co-ownership passages and the exact claim support independently. The audit regression test is authored, not yet run by the assistant.
