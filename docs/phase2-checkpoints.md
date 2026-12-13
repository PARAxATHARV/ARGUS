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
