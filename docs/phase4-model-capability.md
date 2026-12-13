# Model capability before workaround selection

Student direction: improve semantic capability, not just output validity or
checklist coverage. The 4B free-quote alignment probe had zero valid pairs
and semantic errors. The indexed representation is retained as an optional
ablation, not adopted as the default or as evidence of improvement.

The master playbook already calls for model-size comparison. Compare 4B
against 9B using the same original free-quote task, prompt, evidence, NLI
signals, context (6144), output budget (1800), temperature and per-call
timeout (90 s). The timeout is deliberately larger than the original
45 s smoke run for both arms; report this difference. Keep the 4B
baseline and record actual model digests and quantization. One run per arm
is a feasibility pilot, not statistical proof. Repeat with --repeats 3
after confirming feasibility. Run models separately and unload the other
model to reduce memory contention. Inspect quantization before attributing
differences solely to parameter count. Record memory pressure and any
failures on the 16 GB machine; residency snapshots are not peak RAM.

The benchmark includes the four original real pairs plus twelve explicitly
fictional development stress cases. Fictional axes have provisional
AI-authored expectations; no expected labels or injected candidate signal
are sent to the model. The real pair semantic accuracy stays unmeasured
until independently reviewed. A syntactically valid but wrong relation is
not scored as correct. The fictional score is not a frozen or scientific
gold score. Review quotes for actual semantic relevance, not just substring
membership. Preserve all failures and no automatic publication.

Example commands (after confirming local models and available storage):
```bash
ollama list
ollama ps
trace=artifacts/investigations/investigation-9d3d1243b3384c42ab72ed75444e828c.jsonl
comparison=artifacts/claim-ledgers/mt-marion-context-01.json
uv run --offline --frozen --group ann --group ui python -m argus.alignment_benchmark \
  --model qwen3.5:4b --trace "$trace" --comparison "$comparison" \
  --output artifacts/claim-ledgers/benchmark-4b-01.json
ollama stop qwen3.5:4b
uv run --offline --frozen --group ann --group ui python -m argus.alignment_benchmark \
  --model qwen3.5:9b --trace "$trace" --comparison "$comparison" \
  --output artifacts/claim-ledgers/benchmark-9b-01.json
```

If 9B is not installed, preparation is an explicit online model download
(`ollama pull qwen3.5:9b`), not a runtime cloud fallback. Check disk and
memory pressure. Do not select 9B merely because it is larger. Compare
semantic performance on independent review, latency and feasibility; inspect
each axis and preserve uncertain cases. Use a fresh broader development
sample after choosing a candidate; keep frozen questions untouched.

Next capability experiments: compare the selected model on adaptive
investigations and relation extraction with matched evidence and budgets;
improve training data and run actual domain NLI or topic transformer
fine-tuning; measure precision, recall and false acceptance/rejection before
trusted publication. Exact citations and resource limits remain mandatory.
No production defaults changed. Two tests authored, not run by assistant.

## Student result and next comparison

44 tests passed in 2.13 s. The installed 9B model achieved 34/45 raw and 33/45 quote-valid fictional axes versus 30/45 and 23/45 for 4B. Both failed every real pair; proposition accuracy declined and both misrouted same-period opposing values. 9B took 181.659 s vs 172.907 s, reported residency 8.33 GB vs 4.26 GB; quantization not matched. See [measurements](../results/phase4/model-capability-student-summary.json). Advance 9B as a candidate to the [actual investigator model comparison](phase4-investigator-model-comparison.md), not a production default.
