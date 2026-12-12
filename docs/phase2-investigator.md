# Phase 2 investigator

ARGUS uses the local Qwen model through Deep Agents. The model chooses lexical or semantic search and can use evidence from one result to form another query. Python pins the SQLite snapshot and optional publication cutoff, controls the tool budgets, and accepts only references that appeared during the current run. It attaches the indexed source text and offsets itself. The database opens read-only for the investigation.

A submitted report is an **unverified draft** with cited findings and any gaps. Citation validation establishes that an excerpt exists and was available to the model. Semantic support, entity identity, policy applicability and numerical accuracy still require verification. A timeout or exhausted run without a submission is reported as a runtime outcome.

## Run a question

From the repository root, with the [BMW corpus](bmw-development-corpus.md), cached MiniLM and local Ollama ready:

```bash
uv run --offline --frozen argus query \
  --question 'What lithium products did Livent agree to supply BMW under its February 2021 announcement?'
```

Omit `--snapshot` to pin the newest version at the start of the investigation. Use `--snapshot 32` to reproduce runs on the expanded local corpus if that is its snapshot number. `--as-of YYYY-MM-DD` filters by source publication date. Evidence references such as `E1` are local to the run. The report attaches their canonical IDs, source URLs and offsets. Run `argus evidence --id EVIDENCE_ID --db artifacts/bmw-development/corpus.sqlite3` through `uv run --offline --frozen` to inspect the full indexed span.

For a tested dependent lookup:

```bash
uv run --offline --frozen argus query \
  --question "Which supplier signed BMW Group's December 2019 Australian lithium supply agreement? In the July 2024 Mt Marion update, name the other company that jointly owns the operation with that supplier. Cite each fact separately."
```

The recorded run searched for the agreement, then used Ganfeng in a follow-up that retrieved the operator update. The draft cited both separately. The [status report](../PROJECT_STATUS.md) records the model’s errors on other phrasings and the Fenix comparison.

The [configuration](../configs/phase2.toml) sets a 6,144-token context and limits of eight model calls, twelve tool calls and 90 seconds. Each model search returns up to two passages. The harness blocks duplicate searches and reserves up to two submission-only turns when the call budget is ending. It also prioritizes submission when a new turn starts within 15 seconds of the deadline. During those turns, the draft gate can retain valid cited findings and gaps from a parseable submission with malformed entries. It discards findings without valid references and adds an unresolved note if the submission has no valid gap text. The trace records how many entries were discarded. A client timeout stops the run. Server-side cancellation has not been measured.

## Check a saved draft locally

Download the pinned verifier once, then select the trace printed by `argus query`. The checkpoint adds about 568 MB of weights. The check runs on CPU and requires no new Ollama response. [Checkpoint files](https://huggingface.co/cross-encoder/nli-deberta-v3-small/tree/fa2804872c3b4bd748f38c0185cc85775361e735).

```bash
uv run --frozen argus prepare-verifier
uv run --offline --frozen argus check-draft \
  --trace artifacts/investigations/investigation-RUN_ID.jsonl
```

ARGUS reopens the pinned snapshot, verifies the passage hash and exact character offsets, and compares each atomic claim with each of its cited excerpts. It records textual support, contradiction, insufficient evidence, mixed evidence or an unassessed result. Oversize pairs receive the unassessed status with no truncation. Source publication dates and aliases may require separate checks. Multiple neutral excerpts can jointly support a claim and therefore still require review. The draft stays unverified and the saved trace stays available for an independent assessment.

## Inspect sources in Streamlit

```bash
uv sync --frozen --group ui
uv run --offline --frozen --group ui streamlit run src/argus/app.py \
  --server.address 127.0.0.1 --browser.gatherUsageStats false
```

Use the local address printed by Streamlit. Submit a question, then expand its evidence references to see the excerpt, source date, location in the document and original source link. Select **Check claims locally** to add the provisional NLI results after downloading the checkpoint.

## Compare the retrieval paths

```bash
question="Which salar contains the mine identified in IRMA's audit notice for the supplier that announced a multi-year lithium supply agreement with BMW Group in February 2021?"
uv run --offline --frozen argus query --question "$question"
uv run --offline --frozen argus query --question "$question" --strategy single-pass
uv run --offline --frozen argus query --question "$question" --strategy fixed \
  --subquestion 'BMW multi-year lithium supply agreement February 2021' \
  --subquestion 'IRMA lithium mine audit notice salar'
```

Single-pass retrieves four BM25 passages with the whole question. Fixed retrieval takes two BM25 passages per predefined subquestion and merges repeat hits. Both use the same local generator and draft validation. The adaptive investigator may take additional searches. Record actual calls and unique passages when comparing these runs. This is a development check with one question and no independent scoring.

For the Fenix evidence-removal control, build a separate corpus from the same manifest without `irma-livent-fenix-2022` and `irma-fenix-audit`. For the Mt Marion question, omit `minres-mt-marion`. Rerun the matching question with `--db` pointing to the control database. Look for an unresolved location or co-owner, and check that any retained finding still has its original citation. Keep the original database available to resolve citations from earlier runs.
