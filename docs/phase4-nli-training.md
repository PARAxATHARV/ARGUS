# Domain NLI fine-tuning: implementation and annotation protocol

This page records the original BMW annotation and feasibility experiment. For the measured fine-tuning runs on released labels, use the [published-label training guide](decisions/007-published-label-classifiers.md).

The four-configuration investigation experiment did not establish superiority
of 9B or hybrid retrieval. Enhanced 4B cited 5/8 complete sets, 68.75% mean
coverage, but recorded zero successful hybrid searches; enhanced 9B cited
4/8, 56.25% and two deadlines. See [measurements](../results/phase4/enhanced-retrieval-student-summary.json).

## 1. Real gradient-training feasibility smoke

The implementation loads the existing pinned DeBERTa small NLI checkpoint
offline, updates all trainable parameters using PyTorch AdamW, logs loss and
optimizer steps, hashes a tracked encoder tensor before/after, saves
safetensors and evaluates TF-IDF/logistic regression, pretrained and
fine-tuned NLI with the same development/test pairs. No truncation or hidden
model fallback. CPU is the conservative default; MPS is an explicit
experimental option. One fixed configuration, no automatic model selection.
The 24 fictional pairs (12 train / 6 dev / 6 test, disjoint fictional families)
are AI-authored engineering fixtures, NOT domain evidence or scientific gold.
Even a successful smoke is not completion of the reviewed domain experiment.
Do not optimize against the smoke scores.

```bash
ollama stop qwen3.5:9b
ollama stop qwen3.5:4b
df -h .
uv run --offline --frozen --group ann --group ui python -m argus.nli_train \
  --dataset data/nli-fictional-smoke.jsonl --smoke --device cpu \
  --output artifacts/nli/smoke-01
```

Check disk space (project reserve 25 GiB), Activity Monitor and local
checkpoint availability. Training saves a new checkpoint; no production
model changes. A failed/interrupted run can leave a partial output directory;
use a fresh directory for a new run.

## 2. Reviewed real domain data

```bash
uv run --offline --frozen --group ann --group ui python -m argus.nli_dataset \
  --snapshot 32 --windows-per-family 4 \
  --output artifacts/nli/annotation-queue.jsonl
```

Export samples exact stored windows across all 12 source families, with
three blank claim slots per selected window. This is an annotation work
queue, not labeled data. Copy it to a new reviewed JSONL, write one atomic
hypothesis per row, set label entailment/contradiction/neutral, author,
reviewer, review_status approved and a substantive review_note after a
different human checks the evidence and label. Remove unused slots.
Aim to cover all three labels across families, including hard negatives:
different entity/period/metric/scope/unit, obsolete vs amended language,
planned vs completed, and unsupported qualifiers. Contradiction requires
the evidence to actually oppose the claim in matching context; unrelated
or missing information is neutral. Publication dates are not event dates.
Do not treat every differing number as contradictory. Use exact premise
from the queue; if a pair exceeds the tokenizer limit, choose a smaller
exact cited window and validate provenance before training. Avoid repeated
templates, audit near-duplicates and document adjudication. Prefer
additional independent source families and a larger reviewed test set.

Train/dev/test assignment is declared by source family (8/2/2). The test
families are held out of this supervised training, not unseen across prior
project experiments. Do not generate training claims from dev/test families
or use test labels to tune; choose hyperparameters on development data and
evaluate the locked configuration once on test. The loader requires distinct
author/reviewer IDs, approved labels, notes, canonical provenance, one
snapshot, three labels per split, no shared source families, raw source hashes
or identical normalized premises across splits. Review claims are not
authenticated by code. A qualified human must actually review them.
Raw evidence and reviewed files remain local; commit only non-sensitive
aggregate results and fingerprints. When the data is reviewed:

```bash
uv run --offline --frozen --group ann --group ui python -m argus.nli_train \
  --dataset artifacts/nli/reviewed.jsonl --device cpu \
  --output artifacts/nli/domain-01
```

The same trainer reports per-class precision/recall/F1, macro F1, confusion
matrix, unsupported acceptance and false rejection. Do not deploy simply
because weights change or smoke passes. Calibration, review quality,
held-out performance and resource suitability remain required. Three
regression tests authored, not executed by assistant.

Student smoke completed actual training with changed encoder digest, six optimizer steps and 4.935 s runtime. Both pretrained and tuned test macro F1 1.0 on six fictional items. Queue 141 slots, 93 train/24 dev/24 test. See [measurements](../results/phase4/nli-smoke-student-summary.json) and [local annotation workflow](phase4-nli-annotation.md). No domain benefit yet demonstrated.
