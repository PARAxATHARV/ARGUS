# Project status

## Phase 0 passed on the fictional fixture suite

The [master implementation playbook](BMW_ARGUS_MASTER_IMPLEMENTATION_PLAYBOOK.md) is the current design. The [Deep Agents decision](docs/decisions/001-local-deep-agents.md) records the runtime boundary. Phase 1 has a real-data retrieval pilot and the first connected BMW source family. Corpus expansion and independently reviewed evaluation remain pending.

### Verified environment

- ARM64 Mac on macOS 15.6 with 16 GiB unified memory and approximately 31 GiB free when checked.
- Python 3.11.16, Ollama 0.40.21, Deep Agents 0.7.49 and LangChain Ollama 1.2.0. See the [dependency lock](uv.lock) and [fixture config](configs/phase0.toml).
- The tests used local `qwen3.5:4b`, digest `7f3251fa6878a78a606bcb3c074283306e5ad2ea411a7774a9dd98a4bc7f2d13`, with 4K context and temperature zero. The effective tool list was `lookup_record`, `read_evidence`, `read_file`, and `submit_report`. Skill reads were limited to the virtual fixture skill.

### Measured checks

`uv run --frozen --offline --cache-dir artifacts/uv-cache pytest -q` passed **6 tests**, including malformed arguments, unseen citations, incorrect quotes, deadline enforcement, and evidence ordering. The live `argus phase0 --probe-format` run passed **6 of 6 fictional cases**.

| Live case | Observed outcome | Elapsed |
|---|---|---:|
| Direct | Published one cited fixture record | 4.16 s |
| Dependent | The ALDER-17 record supplied CINDER-Q79 for the next lookup. Both records were cited. | 6.61 s |
| Alternate dependent | The BIRCH-24 record supplied EMBER-K42 for the next lookup. Both records were cited. | 5.36 s |
| Bridge removed | Published explicit missing evidence with zero citations | 9.35 s |
| Skill | Loaded the read-only virtual skill and published a cited result | 7.01 s |
| Tool budget | Stopped with no published report | 1.24 s |

The verified JSONL trace is local at `artifacts/phase0/phase0-bd24e6ef1cb2437bb48bdac11b1e9a51.jsonl`. A pull provides the fixture and command to reproduce the experiment.

The student independently reran the supplied Phase 0 command on the Mac and reported six passes. We matched that output to the local trace `phase0-7c5ba6d2f2664bf89393d2d50bc0dd4f.jsonl`. The two dependent cases took 10.30 s and 5.01 s. The removed-bridge case took 8.78 s. The JSON Schema probe reproduced the earlier result.

Early runs exposed premature prose responses and repeated missing-key lookups. The verified run uses a narrower report schema and one bounded nudge to submit if the agent tries to end without a report. The missing-bridge case still issued several unsuccessful lookups. In the native JSON Schema probe, this installed model/adapter did not return a tool call. The working agent uses native tool calls with typed arguments and a Python publication gate. These are fixture observations from one passing run. Production reliability, server-side cancellation and domain verification remain to be tested.

## Phase 1 retrieval pilot verified

- The [public-source pilot](docs/phase1-corpus.md) indexed one USGS PDF, one USGS CSV and the EUR-Lex HTML. Snapshot 3 contained 324 indexed windows. Re-ingesting the same manifest returned `unchanged` for all three records.
- On the 2024 US natural graphite imports question, BM25 and the pinned MiniLM exact search each ranked the USGS report's downloadable PDF page 1 first. The CSV lookup returned row 6 keyed by `Year=2024`. The HTML lookup returned a passage in the EU legal text.
- All 14 repository tests passed. Phase 1 tests cover three parsers, citation offsets, exact and near duplicate handling, snapshot consistency, interrupted publication, scratch BM25, and the topic baseline on synthetic labeled inputs.
- These observations establish that the real-data path runs. The pilot has three sources and no BMW supplier evidence. No held-out quality metric or real topic-classification result is reported.

## First BMW evidence family indexed

- The [BMW lithium development corpus](docs/bmw-development-corpus.md) indexed five real records across PDF, HTML and CSV, with 22 windows in snapshot 5. All five returned `unchanged` on re-ingestion.
- On the documented supplier lookup, BM25 ranked Livent’s announcement first and exact MiniLM ranked it second. Both ranked IRMA’s mine-location notice first when the follow-up used the supplier name. With an as-of date of 31 December 2021, both excluded the 2022 notice. The two evidence IDs resolved to the original PDF crop and the notice heading.
- All 15 repository tests passed, including a regression check that indexing a PDF crop retains the previous full-page citation. The development check used two manual queries. Agent-selected follow-ups and automated abstention for unproven shipments remain to be tested.

Next, expand the initial connected corpus toward the playbook’s 30-document target and continue preparing the independently reviewed evaluation. The Phase 2 investigator will use the same local retrieval interfaces.
