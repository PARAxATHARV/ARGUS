# Local NLI annotation workflow

Historical experiment. The [current training workflow](decisions/007-published-label-classifiers.md) uses existing publisher labels and skips this queue entirely.

The student completed real encoder training (six optimizer steps, changed
encoder tensor digest, 4.935 seconds CPU), but both pretrained and tuned
models achieved 1.0 macro F1 on six fictional test examples. No domain
benefit is established. The real queue has 93 training, 24 development and
24 test slots. See [measurements](../results/phase4/nli-smoke-student-summary.json).

Prepare separate CSV review sheets, with optional local Qwen3.5 4B
suggestions for the training split only. The model receives training
premises, never development or test premises in this proposal workflow.
All model output remains pending; failures leave blank slots. Each
proposal has a provisional claim, label and note, not a gold annotation.
No additional model or dependencies. The optional --no-proposals flag
creates blank sheets if manual authorship is preferred.

```bash
uv run --offline --frozen --group ann --group ui python -m argus.nli_annotation prepare \
  --queue artifacts/nli/annotation-queue.jsonl \
  --directory artifacts/nli/annotation-review-01
```

Open train.csv, dev.csv, test.csv locally in a CSV-capable editor or
spreadsheet application. Keep UTF-8 CSV and exact headers, IDs, split,
family and premise unchanged. Edit only hypothesis, label, author,
reviewer, review_status and review_note. The suggestion_note column is
advisory. For AI-authored train suggestions, retain ai: model attribution
unless a human actually rewrites the example; disclose assistance in the
review note. Human authors must create dev/test examples without copying
training examples or using predictions from the model being evaluated.
A different human must check human-authored examples and record actual
review. For AI-authored suggestions a human must verify and correct them.
Mark approved only after review, or excluded with a reviewer and reason;
do not silently delete rows. Check all qualifiers, especially dates,
scope, source revision, unit and identity. Contradiction requires opposing
claims in matching context, not merely unrelated or incomplete evidence.
Keep claims atomic and vary wording. Preserve the test sheet separately;
do not use it to pick training hyperparameters. Code checks declared
review metadata, not human identity or semantic truth.

```bash
uv run --offline --frozen --group ann --group ui python -m argus.nli_annotation assemble \
  --queue artifacts/nli/annotation-queue.jsonl \
  --directory artifacts/nli/annotation-review-01 \
  --output artifacts/nli/reviewed.jsonl
```

Assembler restores canonical provenance from the original queue, rejects
missing/moved IDs, changed premises and pending decisions, and invokes
existing training split and provenance checks before writing a new dataset.
All source excerpts, annotations and weights stay local. Keep a record of
excluded items and actual reviewers. A 141-slot pilot with only two test
families is small; add further independently reviewed families for a
robust domain evaluation. Do not tune against the test set. Lock the
initial training config (one epoch, batch two, 2e-5, seed 42); if additional
tuning is needed, use dev only and a new independent test set after any
test-informed change. No automatic deployment or publication. Two new
tests authored, not executed by assistant.

## Student preparation result

71 tests passed in 3.16 s. All 93 training suggestions generated across 31 premises, zero recorded failures, 340.569 s. 24 development and 24 test slots remain blank. See [measurements](../results/phase4/nli-annotation-student-summary.json). Do not regenerate or treat successful schema parsing as correct labels. Review the existing local sheets, with actual independent reviewer attribution; only then assemble and train. No changes to the trainer or production verifier.
