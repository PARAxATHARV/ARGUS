# End-to-end model capability comparison

The measured alignment pilot favors 9B on provisional fictional axis accuracy
(34/45 vs 30/45), but both models fail all four real quote gates. Proposition
accuracy falls from 5/11 to 3/11. Neither model solves same-period opposing
values in the fictional probe. 9B is a candidate, not an adopted default.
See [student measurements](../results/phase4/model-capability-student-summary.json). Both local model variants used
MLX and completed 16 calls; 9B quantization metadata was blank. Residency
snapshots were 4.26/8.33 GB, not peak memory. Disk free was 22 GiB.

The next comparison uses the actual unchanged Deep Agents investigator, six
existing retrieval development checks plus the previously used two dependent
questions, at the same snapshot 32 / graph generation 5, context 6144, eight
model calls, twelve tool calls and 90-second deadline. Checkpoints and reranker
are off. All questions and evidence conditions are shared; expected evidence
groups are never sent to the investigator. Only the model changes. Preserve
failures, trace files and unverified findings. The quoted-source match is a
document-and-terms coverage proxy and cannot certify factual correctness,
completeness, or independent ground truth. Review full claim support, gaps,
counterevidence and adaptive behavior blind to model where practical; no
automatic scoring of answer quality from mere citation existence.

```bash
ollama stop qwen3.5:9b
uv run --offline --frozen --group ann --group ui python -m argus.investigation_model_benchmark \
  --model qwen3.5:4b --output artifacts/model-comparison/investigator-4b-01.json
ollama stop qwen3.5:4b
uv run --offline --frozen --group ann --group ui python -m argus.investigation_model_benchmark \
  --model qwen3.5:9b --output artifacts/model-comparison/investigator-9b-01.json
```

Local JSON reports include raw evidence and private traces; do not commit them.
The console provides summary and draft claims, not verified answers. Run on
the same machine with no other model resident; monitor Activity Monitor memory
pressure. Cold first case then warm cases; no repeat stability claim. The
existing 90-second deadline may penalize slower models; record it rather than
silently increasing one arm. The command creates local trace files for completed
runs, so a setup exception may leave partial traces but no summary.

Do not spend further engineering cycles solely on quote-format fixes. Select a
candidate based on real claim quality and resource limits, then assess graph
extraction and pursue actual reviewed domain NLI training data and fine-tuning.
Two new fictional tests authored, not executed by assistant.

## Student result

46 tests passed in 2.27 s. Both models completed four expected cited evidence sets out of eight, mean coverage 56.25%. 4B accepted 8/8 drafts; 9B 7/8 with one deadline. 9B avoided the Livent/Arcadium mix-up but neither resolved date cases or cited the requested CSV. 9B total 306.076 s vs 181.468 s. See [measurements](../results/phase4/investigator-model-student-summary.json). Next compare [enhanced adaptive retrieval](phase4-enhanced-retrieval.md); keep model defaults unchanged.
