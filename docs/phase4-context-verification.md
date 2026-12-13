# Contextual verification diagnostic

The initial real ledger assigned neutral to both Mt Marion claims. The
Australian-origin qualifier was missing from its cited text, while the
co-ownership statement had source support and a publication-date qualifier.
The latter may be a false rejection. Do not treat these two examples or
the qualitative assessment as independent gold.

This experiment compares the identical claim and NLI model using:
- the original cited text alone (baseline ledger);
- cited text with canonical source publication date;
- cited text with publication date and source title;
- the full canonical source span with publication date (unassessed if too long).

It also performs bounded independent BM25 retrieval of each claim at the
same snapshot and cutoff, excludes identical cited passage offsets, validates
source provenance and evaluates new candidate passages. Same-source-family
candidates are marked. This is diagnostic retrieval, not exhaustive
counterevidence search; it does not prove reporting independence.

```bash
uv run --offline --frozen --group ann --group ui python -m argus.context_verification \
  --trace artifacts/investigations/investigation-9d3d1243b3384c42ab72ed75444e828c.jsonl \
  --output artifacts/claim-ledgers/mt-marion-context-01.json
```

All input remains local, using existing models and indexes. The original trace,
ledger and corpus are unchanged. The new JSON file contains source excerpts
and should remain local. The terminal prints diagnostic labels, not approved
facts. No claim is promoted even if a variant predicts entailment. Publication
date must not be interpreted as event date, title claims are source statements,
and label changes do not demonstrate improved accuracy. Independent review,
joint evidence support, alignment of entities, times, metrics, units, scope,
modality and revisions, calibrated verification and structured publication are
still required. The two fictional tests are authored, not run by the assistant.

## Student result

36 tests passed. Metadata changed the ownership prediction from neutral to entailment, while the agreement stayed neutral. Independent retrieval yielded three raw contradictions, two persistent with metadata. These are not verified conflicts. See [measurements](../results/phase4/context-verification-student-summary.json) and [alignment diagnostic](phase4-alignment.md).
