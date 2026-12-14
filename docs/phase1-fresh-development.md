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
