# BMW frozen evaluation preparation

The CLIMATE-FEVER transfer experiment is complete (see [measurements](../results/phase4/climate-transfer-student-summary.json)).
DeBERTa macro F1 .394, unsupported acceptance 90/5732, false rejection
1762/1943. ANLI BERT macro F1 .337. Neither is approved for autonomous
publication. No pytest transcript supplied for the transfer commit.

Follow the master playbook: target 60 distinct queries (minimum 50),
10 exact, 10 semantic, 15 dependent multi-hop, 10 contextual contradiction,
5 temporal, 10 abstention. Keep the gold file outside development access.
Current corpus families have already been exposed in development; plan
fresh held-out source families and index those new sources once without
using them for prompt tuning or supervised training. Do not claim that
the existing development snapshot is a clean held-out corpus.

The independent reviewer authors a local JSONL file with fields:
id, question, category (exact/semantic/multi_hop/context/temporal/abstention),
as_of (ISO date or null), answerability (answerable/partial/unanswerable),
claims (list of objects with claim and evidence_sets), gaps (list),
conflicts (list), author, reviewer, review_status, review_note.
Each evidence_sets item is an alternative sufficient set of citations.
Each citation uses evidence_id, document_id, sha256, anchor, title,
source_url, publication_date, span_start, span_end, text, with exact
canonical offsets. Reviewers must check claims, equivalent sources,
relevance, conflicts, gaps, distinctness and family separation; the
validator only checks declared review and citation integrity. No gold
or question content printed. Keep reviewed JSONL out of Git and out
of development chat. The output is a manifest, not verified accuracy
or a complete scientific freeze. Lock code/config/model digests and
snapshot before evaluation and preserve raw runs for separate scoring.

After obtaining reviewed questions and a pinned held-out evaluation
snapshot:
```bash
uv run --offline --frozen --group training --group ui --group ann \
  python -m argus.frozen_review --reviewed artifacts/evaluation/reviewed.jsonl \
  --snapshot <evaluation-snapshot> --output artifacts/evaluation/review-manifest.json
```

The validator checks documented review and citation integrity. Independent review, semantic distinctness and the held-out source inventory require confirmation outside the validator.

## Compare chat verification

Run both arms on the same reviewed questions, snapshot, graph and Ollama model. The first arm gives Qwen the existing verification tools. The second runs the same tools with automatic final checks and one possible revision. The runner alternates arm order and uses a fresh chat for each run. It passes only the question to the model and keeps the results local.

```bash
uv run --offline --frozen python -m argus.chat_eval \
  --reviewed artifacts/evaluation/reviewed.jsonl \
  --db artifacts/evaluation/corpus.sqlite3 \
  --snapshot <evaluation-snapshot> \
  --output artifacts/evaluation/chat-verification-01.jsonl
```

Use `--development` with an approved development bank for a pilot and add `--case <id>` to select a subset. Frozen comparisons validate at least 50 cases and exclude known development questions. The output records the gold hash, model digest, citation coverage, abstentions, latency and the exact submitted findings. Gold evidence coverage measures whether the needed excerpts appear among the citations. Use the exported `scoring_input` with [the semantic facet scorer](phase5-development-facet-comparison.md) and independent grades for factual recall, unsupported claims and whether each claim's citations suffice. The NLI observations can diagnose errors but are excluded from semantic grading. Record the code commit and keep the bank and output out of Git.
