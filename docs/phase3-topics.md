# Automatic document topic classification — exploratory pilot

The four-label pilot is historical. The [published-label approach](decisions/007-published-label-classifiers.md) evaluates a narrower paragraph-level disclosure prediction.

The existing TF-IDF/logistic regression baseline is extended to learned
predictions over parsed text (not filenames, source IDs, or file extensions).
The four proposed topics are policy, supplier, materials, operations. The
[annotation draft](../data/topic-development-labels.json) is AI-proposed from
manifest titles and source context, NOT reviewed ground truth. Review against
original sources; revise ambiguous labels before reporting scientific metrics.
The materials category has only one source family, so no held-out materials
measure is available in this pilot. The printed report flags absent classes.
No frozen sources or questions should be used.

Run the exploratory pilot on the Mac:

```bash
uv run --offline --frozen --group ann --group ui python -m argus.topic_pilot \
  --snapshot 32 --output artifacts/topics/pilot-01
```

The command trains on disjoint source families, rejects exact duplicate content
across splits, reports per-class precision/recall/F1 and predictions on the
development split, and backfills versioned predictions from stored canonical
spans. It does not re-embed or change evidence IDs or corpus snapshot. Training
and evaluation read the manifest raw files; the backfill reads indexed text.
Keep the raw source files unchanged, and review near-duplicate leakage separately.
The output includes local train/dev manifests, results and model fingerprint.
Probabilities are model estimates, not calibrated confidence.

For later ingestion, pass `--topic-train artifacts/topics/pilot-01/train.jsonl`
to `argus ingest`. This refits the same classifier from the local training data
and stores a prediction for each new version in the same SQLite transaction as
the evidence. Original manifest labels and predictions remain separate; existing
predictions are keyed by version and model fingerprint. Re-ingestion of unchanged
sources with the same model does not re-embed. The classifier remains opt-in
until training labels are reviewed. Backfill is a separate derived-data
transaction, not a new source snapshot. It does not freeze model selection
for in-flight investigators; the investigator does not consume topic labels yet.

This is a statistical baseline, not transformer fine-tuning. Actual model
training/evaluation, reviewed labels, source-family coverage, near-duplicate
review and UI integration remain pending until measured. No new tests have been
executed by the assistant.

## Student pilot result

30 regression tests passed in 1.94 s; predictions stored for all 30 documents. All nine development predictions were operations (accuracy 3/9; macro F1 across four labels 0.125; weighted F1 0.1667). Materials has no development support. This equals the training-majority baseline accuracy on the development set. Labels remain provisional. Do not use topic labels for retrieval filtering. See [measured summary](../results/phase3/topics-student-summary.json). Improve reviewed data and independent source-family coverage before selecting a classifier.
