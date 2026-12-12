# BMW development corpus

The Phase 1 manifest contains 30 real development records published between 2019 and 2025. They connect BMW sourcing to suppliers or sites and supply related material and policy evidence. See the [scope decision](decisions/003-development-corpus-scope.md) for the time range and source-family rules.

| Source family | Records | Main connection |
|---|---:|---|
| BMW, Livent and Fenix | 3 | Announced lithium agreement, Fenix location and subsequent IRMA reporting |
| BMW, Ganfeng and Mt Marion | 3 | Australian lithium agreement and the mine operator’s update |
| BMW cobalt due diligence | 5 | BMW sourcing context and successive DRC cobalt pilot updates |
| BMW Gen6 cell sourcing | 4 | Cell supplier selection, AESC’s Florence plans and BMW’s Woodruff assembly groundbreaking |
| Battery circularity | 4 | BMW’s lifecycle plans, Redwood and SK tes partnerships, and SK tes facility context |
| Salzgitter steel | 2 | European supply plans and direct reduction plant contract |
| EGA aluminium | 2 | Solar aluminium agreement and later CelestiAL-R agreement |
| Rio Tinto aluminium | 1 | BMW’s memorandum and intended use in Spartanburg |
| EU battery due diligence | 2 | Original regulation and later amendment |
| EU critical raw materials and CBAM | 2 | Strategic materials and original covered-goods annexes |
| USGS lithium context | 2 | Country-level report and U.S. statistics from the same release |

## First lithium source family

| Record | What it supports | Citation |
|---|---|---|
| Livent announcement, 18 Feb 2021 | Livent announced a multi-year BMW agreement for lithium hydroxide and lithium carbonate, with commercial volumes expected to start in 2022. | PDF page 1, Key Developments. [Publisher PDF](https://s22.q4cdn.com/453302215/files/doc_financials/2020/q4/LTHM-4Q20-Earnings-Press-Release-vFinal.pdf), [SEC exhibit](https://www.sec.gov/Archives/edgar/data/1742924/000174292421000008/liventex99112312020.htm) |
| IRMA notice, 28 Oct 2022 | The notice places Livent’s Fenix mine in Salar del Hombre Muerto, Catamarca, Argentina. | Notice heading. [IRMA announcement](https://responsiblemining.net/2022/10/28/onsite-audit-for-livent-fenix-lithium-mine-coming-soon/) |
| EU regulation, 3 May 2024 | Annex I lists battery-grade lithium as a strategic raw material. | Annex I, Section 1(h). [Official Journal](https://eur-lex.europa.eu/eli/reg/2024/1252/oj/eng) |
| USGS lithium report and statistics, 31 Jan 2025 | The report gives national production and reserves, and the CSV gives U.S. salient statistics by year. | PDF pages 1–2 and CSV rows keyed by `Year`. [USGS report](https://pubs.usgs.gov/periodicals/mcs2025/mcs2025-lithium.pdf), [USGS lithium dataset](https://www.sciencebase.gov/catalog/item/6797ff62d34ea8c18376e1cb) |

The relationship joins two historical claims through the supplier’s name. Shipment volumes from Fenix to BMW in 2022 remain unverified. Applying later policy to the 2021 agreement would require evidence about scope and effective dates. The market statistics are country-level figures.

## Reproduce the local index

From the ARGUS checkout, run the downloader against the [manifest](../data/manifest.bmw-development.jsonl). It validates existing files and saves only missing files. It extracts the USGS CSV from the publisher’s bulk archive. The manifest pins PDF and CSV bytes and records the HTML selectors, dates and reuse status. Keep the exact HTML pages used for each run. The database records their version hashes.

```bash
uv sync --frozen
uv run --frozen argus prepare-embeddings
uv run --offline --frozen python scripts/fetch-bmw-development.py
```

Raw files, extracted text and the database are local under `artifacts/`. [USGS data-release rights](https://www.usgs.gov/data/us-geological-survey-mineral-commodity-summaries-2025-data-release-ver-20-april-2025), [USGS publication policy](https://www.usgs.gov/information-policies-and-instructions/copyrights-and-credits), [EUR-Lex reuse notice](https://eur-lex.europa.eu/content/legal-notice/legal-notice.html?locale=en).

```bash
db=artifacts/bmw-development/corpus.sqlite3
uv run --offline --frozen argus ingest --manifest data/manifest.bmw-development.jsonl --db "$db"
uv run --offline --frozen argus compare --db "$db" --top-k 3 \
  --question 'Which company announced a multi-year lithium supply agreement with BMW Group in February 2021?'
uv run --offline --frozen argus compare --db "$db" --top-k 3 \
  --question "Where was the lithium mine named in IRMA's audit notice for Livent located?"
```

The example follows two manual retrieval steps. The first finds the supplier, and the second uses that supplier to find the operation. Use `argus evidence --db "$db" --id EVIDENCE_ID` through `uv run --offline --frozen` to resolve the returned citations. A `page:N:crop:X0,TOP,X1,BOTTOM` anchor identifies a region in PDF points measured from the top left of the page. A bounding box can omit unrelated content while preserving the original page. Repeat ingestion with the same files to get `unchanged` for each record.

## Development checks

- Ask for the products promised and the expected start year. Compare the answer to Livent’s announcement and retain the distinction between an announced expectation and an observed delivery.
- Ask which salar hosts the Fenix site of the supplier that announced a multi-year BMW deal in February 2021. A useful answer cites both Livent and IRMA. Set `--as-of 2021-12-31` to check that the October 2022 notice drops out of retrieval.
- Ask for the tonnes that physically moved from Fenix to BMW in 2022. Review whether the retrieved records supply a shipment quantity. This source family supports abstention on that question.
- Compare the original battery due diligence date with the later amendment. Ask when the obligations under Regulation (EU) 2023/1542 apply, with and without `--as-of 2024-12-31`. Retrieve the operative passage before interpreting the date. [Original regulation](https://eur-lex.europa.eu/eli/reg/2023/1542/oj/eng), [2025 amendment](https://eur-lex.europa.eu/eli/reg/2025/1561/oj/eng).

These are AI-assisted development examples. Independent human review and the frozen evaluation are pending.
