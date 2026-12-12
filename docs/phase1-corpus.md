# Phase 1 retrieval pilot

The pilot exercises three real formats on the topic of natural graphite and critical raw materials. Its passages are development evidence. The two USGS files share a source family and should be kept together in any dataset split. The pilot does not establish a BMW-specific sourcing relationship.

- PDF from the [USGS graphite publication list](https://www.usgs.gov/centers/national-minerals-information-center/graphite-statistics-and-information), with the [USGS text and data policy](https://www.usgs.gov/information-policies-and-instructions/copyrights-and-credits).
- CSV from the [USGS Mineral Commodity Summaries 2025 data release](https://www.usgs.gov/data/us-geological-survey-mineral-commodity-summaries-2025-data-release), which identifies CC0 1.0.
- HTML from the [original EU Critical Raw Materials Act](https://eur-lex.europa.eu/eli/reg/2024/1252/oj/eng), subject to the [EUR-Lex reuse notice](https://eur-lex.europa.eu/content/legal-notice/legal-notice.html?locale=en).

Use the [pilot manifest](../data/manifest.phase1-pilot.jsonl) for source metadata and exact PDF/CSV checksums. Raw files, embeddings, and SQLite data live in ignored `artifacts/` paths.

## Reproduce the pilot

From the repository root, prepare the dependencies, model, and inputs once:

```bash
uv sync --frozen
uv run --frozen argus prepare-embeddings
mkdir -p artifacts/phase1-pilot
curl -fL 'https://pubs.usgs.gov/periodicals/mcs2025/mcs2025-graphite.pdf' \
  -o artifacts/phase1-pilot/graphite.pdf
curl -fL 'https://eur-lex.europa.eu/eli/reg/2024/1252/oj/eng' \
  -o artifacts/phase1-pilot/critical-raw-materials.html
curl -fL 'https://www.sciencebase.gov/catalog/file/get/6797fe3fd34ea8c18376e1a3?f=__disk__9a%2F70%2F42%2F9a704249ae14f830308fea6215571166392c4192' \
  -o artifacts/phase1-pilot/graphite.csv
```

Ingest the manifest and compare results on the same corpus snapshot:

```bash
uv run --offline --frozen argus ingest \
  --manifest data/manifest.phase1-pilot.jsonl \
  --db artifacts/phase1-pilot/corpus.sqlite3
uv run --offline --frozen argus compare \
  --db artifacts/phase1-pilot/corpus.sqlite3 \
  --question 'How much natural graphite did the United States import in 2024?'
```

Each hit includes its canonical evidence ID, version hash, source URL, page/section/row anchor, and the exact passage offsets. To see the full cited source span, run `uv run --offline --frozen argus evidence --db artifacts/phase1-pilot/corpus.sqlite3 --id EVIDENCE_ID`. `--snapshot` pins reads to a previous corpus version. `--as-of YYYY-MM-DD` filters by publication date. Run the same ingest command again to check that identical inputs produce `unchanged` results.

## Add your own source families

Create a separate manifest and database for the BMW research corpus. Document access and redistribution status per file. Use one stable `document_id` per source record, keep new versions as new content, and keep revisions, syndicated copies, and closely related documents in one `source_family`. For CSV files, set `csv_key` to a unique column if one exists. For HTML, use an optional `html_selector` to isolate the main text. Keep original files or lawful stable access in local storage.

Before building the final evaluation, map candidate evidence families such as documented battery supply, trade-policy applicability, and mineral market context. Confirm that enough independent multi-source questions are answerable. Group related and duplicate sources before training/development/held-out allocation. Keep frozen questions, gold evidence annotations, and verifier test labels outside the development loop. Have an independent reviewer check the final references against the original passages.

For the Phase 1 topic comparison, give the reviewed training and development manifests disjoint `source_family` values and `topic` labels. Start with `policy`, `supplier`, `materials`, and `operations` where the evidence supports these categories. Then run `uv run --offline --frozen argus topic-baseline --train TRAIN.jsonl --dev DEV.jsonl`. Treat this as a development measure. The exam's transformer fine-tuning and independent evaluation remain separate.
