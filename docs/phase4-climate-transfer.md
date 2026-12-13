# External verifier transfer evaluation

Current source-followup experiment: 77 tests passed; both 4B arms achieved
6/8 complete cited sets, 75% coverage, 7/8 drafts. The optional tool recorded
zero document follow-up calls and no graph traversal. Runtime 233.60 vs
202.45 s. Keep optional/off; no benefit demonstrated. See [measurements](../results/phase4/source-followup-student-summary.json).

FinNLI (Magomere et al., 2025, https://aclanthology.org/2025.findings-naacl.257/)
reports 3304 finance-expert-annotated test pairs. No public downloadable
expert test partition was verified in this investigation. Do not invent a
dataset URL or replace its expert labels with synthetic data. Finance
transfer remains pending.

Use the original CLIMATE-FEVER publisher JSONL for an accessible related
sustainability-domain transfer experiment:
https://www.sustainablefinance.uzh.ch/en/research/climate-fever.html
(Diggelmann et al., 2020, https://arxiv.org/abs/2012.00614).
It supplies 1535 claims, each with five human-labeled Wikipedia evidence
sentences. Evaluate all 7675 sentence/claim pairs and separately the
subset with at least two unanimous recorded votes. Use evidence_label,
not claim_label; no relabeling, training on the external set, calibration
or threshold tuning. Fit lexical comparators only on the already frozen
ANLI train split. Reuse local ANLI BERT final-01 and pinned released
DeBERTa. Record source file hash, training manifest/weights identity,
per-class F1, all-pair accuracy, abstention, unsupported acceptance,
false rejection and per-pair predictions. Correlated pairs and missing
article context limit interpretation. An overlap check on normalized
ANLI training premises is not a full contamination audit.

Download the original JSONL from the publisher page using its download
link. Direct URL was identified but file contents were not fetched by
assistant. Save locally as artifacts/labeled/climate-fever/original.jsonl.
No model download or new dependencies should be needed if the existing
checkpoints are present.

```bash
git pull --ff-only
uv run --offline --frozen --group training --group ui --group ann pytest -q
ollama stop qwen3.5:4b
mkdir -p artifacts/labeled/climate-fever
# After downloading the publisher's JSONL to original.jsonl:
uv run --offline --frozen --group training --group ui --group ann \
  python -m argus.climate_transfer \
  --dataset artifacts/labeled/climate-fever/original.jsonl \
  --output artifacts/labeled/climate-fever/transfer-01.json
```

The loader rejects incomplete/wrong format data; no guessed numeric label
mapping. Keep full pair predictions local. The output is a diagnostic only,
not financial or BMW accuracy and not evidence for a trusted publication
gate. Two fictional unit tests authored, not executed by assistant.
The final independently verified BMW query benchmark remains mandatory.

Student result: full transfer completed, 163.954 s. DeBERTa macro F1 .394 and false rejection 90.68%; neither verifier approved for publication. See [measurements](../results/phase4/climate-transfer-student-summary.json). Proceed to [BMW frozen evaluation preparation](phase5-frozen-preparation.md).
