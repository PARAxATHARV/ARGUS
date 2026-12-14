# Fresh development source acquisition (Step 1)

Three previously unused source families, nine official publisher documents.
The family IDs are conservative connected groups, not independent
corroboration counts. Copper: BMW investment, Jetti financing, Capstone
Pinto Valley operator report. Rubber: buyer/supplier tyre launch plus
the linked conservation announcement. Regulation: original EUDR Article
38 and both December amendments. Keep all versions in one group. Do
not use these families in private confirmation/test material if used
for development tuning. Actual confirmation families remain separate.

Catalog: data/fresh-development-sources.json. Publisher pages and reported
publication dates inspected via web; exact downloadable bytes and parser
selection have not been tested on the Mac. Corporate rights unverified:
local-only copies. EUR-Lex reuse notice applies to legal texts. HTML
selector for original Article 38 and amendment document roots is tentative
until local extraction; unscoped corporate HTML requires review for
navigation, boilerplate and source content. No fabricated retrieval date
or checksum. No new PDF/CSV in this batch: current development snapshot
already contains both formats; final evaluation must separately include
all three. No genuine same-scope conflict acquired here; the EUDR case
is a revision, not positive conflict gold.

1. Acquire via ordinary public URLs and preflight local parsing, retaining
original bytes, actual retrieval dates, receipts and hashes. If access
fails use the official page's lawful manual download, never a challenge
bypass. Manually saved bytes require the actual retrieval date. The tool
does not ingest. If any file fails no manifest is emitted. Review the
whole parsed preview (including selectors and publication dates) and
record source family/event/duplicate equivalence review before ingestion.
If extraction is wrong adjust a local copy of catalog and use a new
staging directory with the original bytes and receipts. Keep source
review and raw files local.

```bash
git pull --ff-only
uv run --offline --frozen --group training --group ui --group ann pytest -q
uv run --offline --frozen --no-sync python -m argus.fresh_development prepare
```

Here uv's --offline only prevents dependency resolution/network access by
uv; the Python acquisition explicitly uses the listed public URLs.
Review artifacts/bmw-development/fresh-01/parsed-review.json and manifest.jsonl.
The actual student retrieves and validates the sources, not ChatGPT.
After source review, use existing ingestion path and existing encoder:
```bash
uv run --offline --frozen --no-sync argus ingest \
  --manifest artifacts/bmw-development/fresh-01/manifest.jsonl \
  --db artifacts/bmw-development/corpus.sqlite3
```
Keep original snapshot 32 / graph generation 5 accessible. Use actual new
snapshot from ingestion, then full graph build at that snapshot using
the existing resumable cache; do not assume new snapshot/generation IDs.
Do not reset or replace the old database.

2. data/fresh-development-questions.json contains ten AI-authored **pending**
development proposals, not training annotations or independent test gold.
The questions include exact, semantic, multi-hop, temporal, revision and
partial/missing evidence. The two-hop Jetti case requires both source
links; confirm all equivalent spans before claiming dependency. Related
rubber disclosures contain common event content; do not count as distinct
corroboration. Missing-evidence proposals require review of all eligible
corpus sources, not just the named family. The 30-question development
target and separate fresh confirmation families remain open.

After ingestion, run review-pack with actual new snapshot:
```bash
uv run --offline --frozen --no-sync python -m argus.fresh_development review-pack \
  --snapshot ACTUAL_SNAPSHOT \
  --output artifacts/evaluation/fresh-development-pending.jsonl
```
It uses canonical database spans and exact offsets, never generated quotes.
Ambiguous/no matches remain in .notes.json; no fabricated evidence.
Review all claims, alternative sufficient evidence sets and cutoff scope.
Add reviewed inclusion-minimal diagnostic_packet to selected answerable
cases; the tool leaves it empty. Preserve AI authorship. Actual named human
reviewer completes reviewer/review_note/review_status only after checking
the full source. Keep all approved material local and use the existing
development freeze and paired comparison workflow. No examiner questions,
private source families or gold requested or generated.

Two fictional tests authored; local suite, acquisition, source review,
ingestion and semantic review pending. Original exam PDF and independent
test custodian still outstanding. Do not mark the handoff gate complete.

## First acquisition attempt

88 tests passed (5.04 s). Four of nine sources passed initial content checks; five failed. See [measurements](../results/phase1/fresh-development-acquisition-01.json). No manifest was produced. Preserve the four valid downloads and receipts. Move the failed BMW HTML and its receipt to a separate local quarantine directory before saving a replacement; never overwrite a receipt to make changed bytes look authentic. Use ordinary browser access to the exact catalog URLs and save the HTML document (not a PDF, screenshot, login page or shortcut). Then run `python -m argus.fresh_development prepare --local-only --manual-retrieved-date YYYY-MM-DD` through the existing uv environment, with actual retrieval date for the manually saved files. If dates differ, record individually in acquisition receipts rather than assigning a fictitious date. If content checks still fail, inspect the raw HTML and actual parser selection before modifying the catalog. No source replacement, access-control circumvention or weakened marker checks. Review all parsed spans and family equivalences before ingesting.

## Automated original-release acquisition endpoints

The first student acquisition produced four validated preflight files and five failures.
The assistant verified the original BMW English article and its official offline PDF
attachment (T0406099EN/570494); Capstone's own press release explicitly links the
Business Wire release 20200727005208. The EU Publications Office documents its
CELLAR content-negotiation API at
https://op.europa.eu/en/web/cellar/cellar-data/publications.
Request original CELEX 32023R1115, 32024R3234 and 32025R2650 with
Accept: application/xhtml+xml and Accept-Language: eng. These are original acts,
not consolidated substitutions. For the amendment XHTML endpoint parse the body
rather than the EUR-Lex webpage wrapper; for the original retain the Article 38
selector. Parser compatibility is not verified. The BMW PDF is an alternate
manifestation of the same official release, not independent evidence. The
Business Wire version is the issuer's linked distribution; its full page was
not accessible to assistant web lookup. No new source or family ID.

The assistant attempted direct byte downloads from the execution environment
but network resolution/download failed. No actual source bytes obtained or
committed. The code now tries these explicit catalog alternatives when a
primary fails, retaining all original bytes and receipts, same marker checks,
and actual successful endpoint as manifest source_url. The original source
URL and alternate label are recorded in limitations and receipt. Preserve
failed primary files rather than overwrite them. Existing successful files
are reused. No access-control evasion, reconstructed HTML or fabricated
source hash. If all endpoints fail, no manifest is emitted.

Run from repository (existing staging directory, no manual movement necessary):
```bash
git pull --ff-only
uv run --offline --frozen --group training --group ui --group ann pytest -q
uv run --offline --frozen --no-sync python -m argus.fresh_development prepare
```
Only after all nine are prepared, inspect parsed preview and family scope
before ingestion. Two new fixture tests authored, not locally executed.

## Second acquisition attempt and targeted correction

Student measured 89 passing / 1 failing tests in 5.20 s and seven successful
preflight files, including all three official CELLAR legal acts. See
[measurements](../results/phase1/fresh-development-acquisition-02.json). Fix the optional limitations KeyError using the
DocumentInput default semantics. Existing failing regression retained and one
additional provenance fixture added.

The original BMW and Capstone endpoints remain unsuccessful. Append (never
reorder, so prior cached receipt paths remain valid) the exact BMW link from
Jetti's dated announcement, then the Jetti-hosted excerpt
https://www.jettiresources.com/2022/12/bmw-group-invests-in-novel-process-for-copper-extraction .
This is a distinct, partial investee publication of the same event, not the
full BMW release. If selected, the manifest records Jetti as issuer and
the narrower scope; review whether the required investment facets are
supported. No other BMW facts may be attributed to missing text.

For Capstone append the original archived PDF URL cited in USGS's Copper
2020 Minerals Yearbook and Capstone's technical report, then the Business
Wire release reproduced on MarketScreener
https://www.marketscreener.com/quote/stock/CAPSTONE-MINING-1409597/news/Capstone-Mining-to-Expand-Leaching-at-Pinto-Valley-300-to-350-MIbs-of-Low-Cost-Copper-Cathode-Pr-30995302/ .
The latter is syndicated content of the same event. If selected, source
URL and limitations explicitly identify the syndication. It contains
unrelated contemporary financial data: inspect the parsed preview and
scope to the historical article before ingestion, using a local reviewed
catalog selector and a fresh staging directory if necessary. Neither
alternate is an independent corroboration. No changes to content markers,
existing files or family IDs. No raw publisher bytes committed.

Assistant direct curl attempts for Jetti and Capstone archive failed DNS
resolution. The official archive download and Mac parser compatibility
are not verified. Jetti and MarketScreener article content was verified
through web reading, not raw downloads. No fabricated replacements or
approval. All nine still required for this prepared batch; no manifest
if an acquisition fails. Run tests and prepare again in the existing
staging directory. Actual source review remains mandatory.

## Successful final acquisition preflight

Student diagnostic confirmed the downloaded Mexico Mining Center HTML contains the dated Capstone article along with contemporary market widgets. The previously missing content resulted from root selection. The student selected the exact article container, verified existing markers and additional completeness/exclusion checks, and retained the original acquisition receipt and bytes (SHA-256 ef1cf6d16620d5e052e00f03c4aff484148918419636b9d506b633dc8c75cb06; 13467 extracted characters). The catalog now matches the tested local descriptor; no further mirrors or global parser changes. All nine documents passed `prepare --local-only` and generated manifest.jsonl and parsed-review.json. See [measurements](../results/phase1/fresh-development-acquisition-03.json). Review the complete extracted preview, legal operative clauses, historical scope, alternative-source attribution and family/event equivalences before ingestion. The last measured regression suite remains 91 passing; no rerun after catalog change. No source review approval or new snapshot claimed.

## AI-assisted source review before ingestion

[Recorded review](../results/phase1/fresh-development-source-review.json) binds the two uploaded artifacts by SHA-256. All nine manifest/preview IDs, URLs, family labels and recorded raw hashes match. The text supports the proposed positive facts with narrowed attribution and modality; no full-corpus absence claim approved. Minor tyre download-interface strings, image names, historical boilerplate and figure captions remain documented noise. No current market widget markers in the scoped Capstone extract. EUDR Article 38 operative replacement dates confirmed; not a current consolidated-law opinion. The related tyre launches and the copper metric restatement are not independent corroboration. Revised pending development questions use more specific literal hints tested against extracted sections; canonical citations still require the new snapshot. The AI review does not certify raw bytes, table/figure fidelity or independent human review. Student must review/accept scope and verify local raw hashes before ingesting, and use actual resulting snapshot and graph generation. Preserve snapshot 32 / generation 5. All question rows remain pending.

## Incremental ingestion measured

[Recorded run](../results/phase1/fresh-development-ingestion.json) confirms all nine local raw bytes match manifest hashes and all nine documents indexed into snapshots 33 through 41 (161 chunks). No near-duplicate candidates reported, which does not establish source-family independence. The student's pull aborted because the validated local catalog conflicted with tracked remote edits, so 91 tests/5.41 s and ingestion ran on 4a098dd6 with the local catalog change, not the latest remote checkout. Preserve that edit in a path-scoped stash, fast-forward and rerun regression tests; do not reingest or rerun prepare. Use actual snapshot 41 for full-window graph build under existing model/alias settings and pending canonical review pack. The old snapshot 32/generation 5 must remain available, never used as fallback for 41. Expected counts 39/357 require actual confirmation. Human question review and full-corpus absence verification remain pending.

## Graph generation 6 and canonical candidate pack

[Measured results](../results/phase1/fresh-development-graph-06.json): 357/357 windows, 196 reused, 161 new; 2752 mentions, 68 proposals, 56 rejections, 12 assertions. Full processing is not extraction recall. Current ontology includes supply_agreement, owns, operates, located_in, associated_with_site and recycles_for, but not explicit investment or technology partnership. Audit original fresh-window cache using `python -m argus.graph_cache_audit --snapshot 41 --config-key 0820b317561ef9d0dd87d5f59d7f66068e4b8c93ed6225cf6153943dc251566d --output artifacts/evaluation/fresh-graph-cache-audit.json` before changing prompts or gates. No model replay. Review-pack produced ten pending questions with zero unresolved hints and missing sets. This proves literal matching only, not semantic sufficiency; inspect exact excerpts, minimal packets and full-corpus missing-evidence cases before independent approval. Keep old graph generation and new graph immutable.

## Cached proposal audit and additional-predicate pilot

[Measured audit](../results/phase1/fresh-graph-cache-audit-summary.json): 161 fresh windows, 153 empty, 8 proposals (5 supply agreement, 3 owns), all rejected by bounded span/cue gate. Investment and technology partnership should not be forced into supply agreements; site association is weaker than ownership. New experimental `python -m argus.relation_scope_pilot --snapshot 41 --generation 6 --output artifacts/evaluation/fresh-relation-scope-pilot.json` uses same model and cached NER, new prompt/schema for four additional relations, exact quote offsets and conservative gate. Corporate 66-window subset only; does not change published graph or cache or measure recall. Review every proposed candidate and missed gold before any production change, then confirm on fresh families. Ten question records and 15 positive atoms inspected; proposed compact local bank remains pending. Two gaps require full eligible corpus search, independent review and canonical DB validation before freeze; no private final evaluation.

## Scope pilot outcome

[Measured summary](../results/phase1/fresh-relation-scope-pilot-01.json): 100 tests passed, 66 corporate windows processed, zero execution errors, one surface-grounded candidate pending semantic review. No promotion or graph rebuild. Inspect actual record before choosing another extractor change. Do not equate candidate count or successful processing with relationship accuracy; no reviewed relationship gold yet. Complete independent question review and baseline in parallel with diagnostic analysis, not contingent on expanded ontology.

## Independent development review workflow

[Scope pilot review](../results/phase1/fresh-relation-scope-pilot-review-01.json): one valid AI-reviewed investment assertion, 65 empty windows, no production promotion. Before evaluation, run `python -m argus.development_review prepare --snapshot 41 --bank artifacts/evaluation/fresh-development-ai-reviewed-pending.jsonl --directory artifacts/evaluation/fresh-review-01`. This validates canonical citations and inclusion-minimal packets, creates review-packet.json, decisions.json and complete cutoff-specific canonical source exports for each gap case. Reviewer must actually read and judge evidence, check all eligible sources for gaps and equivalents, and document case-specific reasons in decisions.json; do not approve mechanically. If corrections needed, revise pending bank and prepare in new directory. No raw publisher redistribution. Finalize only after human review with `python -m argus.development_review finalize --snapshot 41 --bank artifacts/evaluation/fresh-development-ai-reviewed-pending.jsonl --directory artifacts/evaluation/fresh-review-01 --output artifacts/evaluation/fresh-development-reviewed.jsonl`. It reconstructs packet/gap hashes and invokes existing review metadata/citation validation. Human identity and semantics remain attested. Freeze/run baseline then checked under generation 6; do not use final held-out questions or relabel AI as human. New tests not executed yet.

## Independent review preparation outcome

[Recorded run](../results/phase1/fresh-development-review-preparation.json) confirms 103 passing tests and successful preparation of ten pending cases. Jetti delivery gap export contains 21 eligible canonical documents/26 spans; achieved conservation area gap export contains 14 documents/19 spans. Structural validation and inclusion-minimality are not semantic sufficiency. Review `review-packet.json`, `gap-fresh-jetti-absent.json`, and `gap-fresh-rubber-partial.json` in `artifacts/evaluation/fresh-review-01` with an independent human reviewer. AI may assist screening but cannot provide the human attestation. If any case is ambiguous or has missing alternative evidence, correct the pending bank and prepare a new directory. Otherwise document each genuine decision and gap review in `decisions.json`, finalize, then freeze. The original source exports and packet hashes must remain unchanged; no graph rebuild needed.

## Uploaded review artifact screening

[AI screening report](../results/phase1/fresh-development-review-screening.json) records matching packet/bank/case/gap fingerprints, 10 cases/15 positive atoms and two gap screenings. No shipment quantity attributable to BMW or achieved October 2021 conservation area located in the eligible extracted text. Not proof of absence outside corpus; short excerpts/figures and equivalent evidence coverage remain limitations. All decisions pending. Follow [reviewer guide](fresh-development-reviewer-guide.md) for genuine case-specific independent review, then finalize and freeze. No new code, inference or graph change.
