# Project status

## Automatic claim checks · 15 December 2026

Chat now runs the pinned DeBERTa verifier on final claim wording and its exact cited excerpts. The same Qwen agent can revisit flagged findings once when budget remains. Checked results are attached to each claim, and the reply retains a cited draft if a revision cannot finish. The Workspace selector is near the top of the sidebar. `main` contains the working app and research commands. [Chat guide](argus-chat.md#read-claim-checks)

The regression suite passed 153 tests. Ruff and the offline lockfile check passed. A local Ollama smoke run completed greeting, local corpus, attachment and explicit verification turns on snapshot 41 and graph generation 6. The paired runner records required evidence coverage, gap-only replies and latency on an approved question bank. The first three-case development run showed the same required evidence-set coverage in both arms. The unanswerable case exposed an off-topic finding and, on replay, a malformed final submission. The prompt now asks for an explicit gap when evidence only provides background, and reserves a correction opportunity when the agent has retrieved evidence. The independent frozen BMW test bank is still pending. [Evaluation procedure](phase5-frozen-preparation.md#compare-chat-verification)

## Brave Search integration · 15 December 2026

The chat can use Brave Web Search when `ARGUS_WEB_PROVIDER=brave` and `BRAVE_SEARCH_API_KEY` are exported in the launch shell. Brave results are temporary leads. The agent turns them into citations by reading eligible publisher pages through the existing public-page client. The student confirmed that the account's direct Brave API request returned results. The ARGUS regression suite passed 134 tests, and local Qwen selected web search, opened a simulated Brave lead and cited its publisher excerpt. A live authenticated app run uses the student's locally configured key. [Launch setup](../README.md#optional-live-web)

With a configured provider, Auto now offers web search by default and exposes the session switch beside the composer. The chief can reconsider a tool-free draft within the same call budget. Local Qwen used both web tools to answer a current weather prompt and a follow-up based on the previous subject, using simulated search and publisher responses. It answered a greeting with zero web requests. The regression suite passed 139 tests.

In the student's reported follow-up, Brave returned four leads and three publisher reads timed out. The turn used its remaining calls without submitting a cited response. ARGUS now prioritizes diverse publisher hosts in the lead list, lets Qwen nominate alternates and uses the last available action to request findings and gaps. The regression suite passed 143 tests. Local Qwen also produced a cited reply using simulated Brave discovery and a live BMW publisher page.

## Conversational application · 15 December 2026

Streamlit now opens into a persistent chat backed by one local Qwen3.5 4B Deep Agent. The chief can reply directly, select contextual local retrieval and graph tools, inspect chat attachments, browse through an enabled Tavily or SearXNG provider and check claims with independent DeBERTa. Sources, canonical anchors, cutoffs and tool activity are visible in chat. The previous research pages and benchmark paths remain available.

The branch started at `0a09040d0b117962f4f16f75ee21a7cad59f5fec4ea37ecc820340059a3a5f74` with 107 passing tests. The integrated suite passed 130 on the local Mac. The Qwen smoke recovered the cited Livent products and linked the Jetti Resources follow-up to Pinto Valley. It returned both rows of an attached CSV and exercised DeBERTa at the user's request. The web adapters and hybrid workflow passed mocked integration tests. No provider credentials or administrator-controlled SearXNG instance was configured for the live run. The web-enabled live checks displayed that limitation. The final hybrid prompt exhausted its tool budget after retrieving local evidence. No live web result or successful hybrid synthesis is claimed for that run.

The local smoke used snapshot 41 and graph generation 6. No new training, graph promotion or corpus rebuild was needed. Chat claims remain provisional. The ten-case historical baseline still contains nine accepted drafts and one runtime error. Independent BMW release validation and examiner evaluation are open. [Operating guide](argus-chat.md) · [Architecture decision](decisions/008-conversational-chief-agent.md)

## Current model decision · 13 December 2026

Published labels now supply the training, validation and test workflow. Both compact BERT encoders were fine-tuned locally. Climate paragraph detection scored .909 macro-F1 on 400 test examples. Three-way NLI scored .375 on 1,000 ANLI examples and called 306 unsupported examples entailed. The climate classifier is an optional source tag. The new NLI checkpoint remains experimental. Independently verified BMW question evaluation is still open.

The audit reproduced the eight-trace retrieval/citation coverage gap, fixed lost graph qualifiers during retrieval fusion and aligned ordinary draft provenance checks with ledger checks. A live 4B query selected BM25 and graph, returned a complete candidate path and omitted a co-owner in its draft. The complete regression suite passed 73 tests. See [model audit, limitations and commands](decisions/007-published-label-classifiers.md) and [measured results](../results/phase4/published-label-classifiers.json). Earlier entries below preserve the implementation history.

## Phase 0 passed on the fictional fixture suite

The [master implementation playbook](archive/implementation-playbook.md) is the current design. The [Deep Agents decision](decisions/001-local-deep-agents.md) records the runtime boundary. Phase 1 has a real-data retrieval pilot and the first connected BMW source family. Corpus expansion and independently reviewed evaluation remain pending.

### Verified environment

- ARM64 Mac on macOS 15.6 with 16 GiB unified memory and approximately 31 GiB free when checked.
- Python 3.11.16, Ollama 0.40.21, Deep Agents 0.7.49 and LangChain Ollama 1.2.0. See the [dependency lock](../uv.lock) and [fixture config](../configs/phase0.toml).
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

- The [public-source pilot](phase1-corpus.md) indexed one USGS PDF, one USGS CSV and the EUR-Lex HTML. Snapshot 3 contained 324 indexed windows. Re-ingesting the same manifest returned `unchanged` for all three records.
- On the 2024 US natural graphite imports question, BM25 and the pinned MiniLM exact search each ranked the USGS report's downloadable PDF page 1 first. The CSV lookup returned row 6 keyed by `Year=2024`. The HTML lookup returned a passage in the EU legal text.
- All 14 repository tests passed. Phase 1 tests cover three parsers, citation offsets, exact and near duplicate handling, snapshot consistency, interrupted publication, scratch BM25, and the topic baseline on synthetic labeled inputs.
- These observations establish that the real-data path runs. The pilot has three sources and no BMW supplier evidence. No held-out quality metric or real topic-classification result is reported.

## First BMW evidence family indexed

- The [BMW lithium development corpus](bmw-development-corpus.md) indexed five real records across PDF, HTML and CSV, with 22 windows in snapshot 5. All five returned `unchanged` on re-ingestion.
- On the documented supplier lookup, BM25 ranked Livent’s announcement first and exact MiniLM ranked it second. Both ranked IRMA’s mine-location notice first when the follow-up used the supplier name. With an as-of date of 31 December 2021, both excluded the 2022 notice. The two evidence IDs resolved to the original PDF crop and the notice heading.
- All 15 repository tests passed, including a regression check that indexing a PDF crop retains the previous full-page citation. The development check used two manual queries. Agent-selected follow-ups and automated abstention for unproven shipments remain to be tested.

## 30-document development corpus verified

- The student reran the five-source setup and reproduced both supplier and mine-location checks. Two refreshed HTML files advanced that local database to snapshot 7.
- Adding 25 sources to a copy of snapshot 7 produced snapshot 32 with 30 active records and 196 indexed windows. The five existing records were unchanged, the old Livent citation resolved to the same evidence, and a repeat ingest returned `unchanged` for all 30 records. All 16 repository tests passed.
- On the larger corpus, the Livent passage ranked first with BM25 and fifteenth with MiniLM. Ganfeng passages outranked it in dense retrieval. Both strategies ranked the Fenix notice, the BMW–Ganfeng announcement and the Mt Marion update first on their respective development queries.
- Both strategies ranked the 2025 EU battery amendment first after removing the 2024 publication cutoff. The window containing the actual amended date ranked seventh with BM25 and fifteenth with MiniLM. This illustrates why a retrieved document ID alone does not establish that the answer-bearing passage was found.

The student reproduced the expanded ingestion and reached snapshot 32. The [source scope decision](decisions/003-development-corpus-scope.md) records the date range and evidence families.

## Phase 2 investigator wired to real evidence

- The [investigator](phase2-investigator.md) binds lexical, dense and read tools to one read-only corpus snapshot. The draft gate checks that every citation appeared during the run, attaches source excerpts, and labels the result unverified. The Streamlit inspector was checked for the input form, draft status, cited excerpt and original source link.
- All 17 repository tests passed. The fictional Phase 0 dependent case also passed after the shared harness change. The new corpus test verifies read-only access, older snapshot reads, duplicate-search handling and rejection of an unseen reference.
- In a live direct lookup, Qwen3.5 4B used the February 2021 Livent release to identify the two lithium products in 17.13 s. This run used the earlier 4K context. The final Phase 2 configuration uses 6,144 tokens.
- On the Fenix question at snapshot 32, the adaptive run submitted an incorrect draft in 18.41 s. It combined the 2021 supplier announcement with the later auditor’s company name and omitted a citation to the agreement. Single-pass and fixed retrieval submitted drafts with both passages in 11.95 s and 14.14 s. In the 28-record control without both Fenix sources, the investigator reported the missing location and did not submit a location claim. The control took 51.79 s and put the supplier detail in its gaps instead of retaining a cited finding.
- In the Australian lithium case, the agent used Ganfeng from its first search to find the Mt Marion operator update. With the question phrased as “the other company that jointly owns” the operation, it named Mineral Resources and cited both sources separately. An earlier wording returned the same sources but named Ganfeng as its own partner. Removing the operator update led to a 90-second deadline with no draft. These runs show both sensitivity to wording and a failure to reliably turn missing evidence into a submitted gap.

## Provisional NLI claim checks

- The student reran the Livent question on snapshot 32. Qwen3.5 4B read the correct second-ranked passage and returned lithium hydroxide and lithium carbonate in 16.38 s. It listed quantities and timing as gaps although the question asked for product names.
- The pinned DeBERTa checkpoint returned textual support for that claim when run against the saved trace. The negative control denying the agreement yielded contradiction. A claimed 50,000-tonne delivery and a claim that expected 2022 commercial volumes actually began both yielded neutral. The earlier unsupported company-name claim in the Fenix draft also yielded neutral. The Mt Marion draft’s two claims yielded neutral on their individual cited excerpts. One premise omits the Australian origin and the other model input contains passage text without the publication date.
- `argus check-draft` and the optional Streamlit check re-resolve exact passages from the pinned snapshot. The checker records its predictions while preserving the unverified draft status. It skips overlength pairs instead of truncating evidence. The Streamlit test rendered the real entailment result and retained the unverified banner.
- After tightening the gap instructions, the Livent question returned the same cited finding and no gaps in 13.20 s. The Mt Marion removal control entered both reserved submission turns. Both draft submissions failed validation and the run ended at the model-call limit in 71.71 s. Record this as a runtime failure, separate from a submitted gap. All 17 tests passed, including rejection of altered excerpts, later snapshots and publication cutoffs that exclude the citation.

This pretrained check has development observations only. Calibrated decision rules, entity and date checks, independent annotations and frozen evaluation remain pending.

## Partial draft recovery

- The student reproduced the pinned offline NLI check for the Livent finding. The cited excerpt returned entailment on snapshot 32.
- In the Mt Marion removal control, the investigator retained the cited Ganfeng finding, discarded one malformed finding and recorded an unresolved detail in 53.49 s. The NLI check of the retained finding returned neutral. On the full corpus, the Livent question returned its cited finding with no gaps and no recovery in 13.09 s.
- All 19 tests passed. The submission regression tests cover ordinary rejection of malformed entries, denial of new searches during submission-only turns, removal of unseen and missing citations, and preservation of submitted gaps or addition of an explicit unresolved note.

## Phase 3 entity and relationship retrieval pilot

- The [relationship pilot](phase3-relationships.md) built 44 DistilBERT entity mentions and five candidate assertions from five evidence windows at snapshot 32. The Livent passage contained organization mentions for Livent and BMW Group at the stored offsets. Exact excerpt and entity offsets were checked for every assertion. Re-running the build reused its generation without loading the models.
- The graph returned the BMW Group–Ganfeng Lithium–Mt Marion path using the agreement and joint-ownership excerpts. On the same question and snapshot, BM25 returned the ownership source in its top three and MiniLM returned neither required source in its top three. The graph used exact entity names and a selected source slice. This is one development comparison without independent relevance judgments.
- The investigator chose lexical search followed by relationship search and submitted a draft citing both sources in 41.68 s. A 31 December 2023 cutoff excluded the 2024 Mt Marion edge. The current build did not produce a Fenix location path. An earlier build mislabeled agreement polarity and treated distance from a city as containment. The delivered extractor uses narrower source cues and keeps agreement parties separate from direction of supply.
- All 20 tests passed, including ambiguous aliases, preserved opposing ownership assertions, cutoff handling, source offsets and reading a pinned generation after a new corpus upload.

## Phase 3 fusion and reranking pilot

- The [retrieval comparison](phase3-retrieval.md) ran six AI-assisted development cases on snapshot 32. With up to five distinct passages returned per case, BM25 completed 2, exact MiniLM 3, RRF 4 and reranking 4. Mean evidence-group coverage was 41.7%, 50%, 75% and 75%, respectively. Reranking improved the positions of the Livent and USGS CSV passages. The amendment date and the complete Mt Marion chain remained retrieval misses at five.
- The optional investigator tool used the real local checkpoint to rank already retrieved references when invoked directly. The live Ollama probe answered the simple Livent query through lexical search and source reading. The model did not invoke the reranker on that probe.
- All 23 tests passed, including same-passage evidence matching, hand-computed reciprocal ranks, ranking multiple windows from one source span before deduplication, and preserving existing evidence references in the investigator. Full-corpus and incremental relationship extraction, reviewed extraction labels, topic classification and approximate-index evaluation remain pending.

## Phase 3 ANN comparison — implementation pending verification

A development-only [exact versus HNSW benchmark](phase3-ann.md) has been added on the ANN branch. It reuses stored normalized embeddings and preserves snapshot and publication cutoffs. The student reported local modifications to pyproject.toml and uv.lock from the interrupted Codex session (Chroma 1.5.9 optional ann group; approximately 25 GiB available). The dependency changes remain local until validated and committed. No new test or benchmark has been run in the chat environment. Next: verify the locked environment, execute all tests including real Chroma, and collect the snapshot 32 benchmark and snapshot 7 to 32 update report. Earlier Phase 2 removal and Phase 3 extraction/classification gates remain open.

## Phase 3 ANN comparison — student execution recorded (2026-12-13)

- On the student's Mac, `uv lock --check` resolved 179 packages; Chroma 1.5.9 installed and all 26 tests passed in 2.41 seconds. The student supplied the terminal transcript. The assistant has not independently executed the tests or inspected the raw results JSON.
- Snapshot 32, six development cases, five repeats: ANN Recall@5 = 1.0 over 30 measurements; both methods completed 3/6 evidence sets and achieved 50% mean evidence-group coverage. Median preloaded search: exact 0.0331465 ms vs HNSW 0.277813 ms (8.38x slower HNSW). P95: 0.0490266 vs 0.4225189 ms.
- Unfiltered population: 196 windows; cutoff 2024-12-31: 160 windows. Snapshot 7 to 32 adds 174 windows, retains 22, removes zero. Chroma ID membership validation and unchanged SQLite-vector checks passed; the matching fingerprint describes the SQLite population, not an independent checksum of Chroma vectors.
- Retain exact NumPy for production at this size. See [decision](decisions/004-exact-search-default.md), [experiment](phase3-ann.md) and [transcribed aggregate results](../results/ann/snapshot32-student-summary-2026-12-13.json). Full per-query report remains local; isolated memory, cold-cache timing, larger-scale behaviour and production incremental ANN publication are not verified. Offline uv resolution is not proof of network isolation.
- The student's local `pyproject.toml` and `uv.lock` still need committing on the ANN branch and merging through review. The sync omitted the optional UI group, so restore with both groups. The VIRTUAL_ENV warning indicates a different activated environment; uv used the project environment instead.
- Next: preserve the validated lock, collect the raw report for local research records, and return to the earliest unresolved real-corpus dependent retrieval/removal gate before closing later phases. Classification, extraction coverage and independently reviewed labels remain outstanding.

## Phase 2 checkpoint diagnostic experiment — pending verification

The student published the validated ANN lock at f4b6b42 and restored UI dependencies. ANN review PR #1 is open. The next branch adds an opt-in CLI checkpoint experiment, preserving unverified candidates separately from failed reports and tightening snapshot-aware passage inspection. No local test has been executed for this change. See [checkpoint experiment](phase2-checkpoints.md). Next: run regression and Phase 0 checks, then compare full and bridge-removed development runs with checkpoints off/on. Phase 2 remains open.

## Phase 2 checkpoint diagnostics — full-corpus student probe

- Student Mac at 5c7bc26: 28 tests passed in 7.72 s; six Phase 0 cases reproduced their expected outcomes. Native JSON Schema tool probe still returned false for both checks. The local fixture trace is recorded in the aggregate summary.
- Both full-corpus Mt Marion runs (snapshot 32, graph generation 4, same Qwen digest and context) accepted unverified drafts citing the same two sources. Baseline 14.461 s, 3 model/3 tool calls; enabled 19.334 s, 4 model/4 tool calls, one malformed report then corrected. Both had zero checkpoint saves. The second query did not include the discovered supplier name. No live evidence-dependent follow-up or checkpoint recovery is established by this pair.
- The first cited excerpt supports Ganfeng and its subsidiary's agreement with BMW, not the Australian origin qualifier. The second explicitly states Mineral Resources and Jiangxi Ganfeng Lithium co-own Mt Marion; the July 2024 date is source metadata. These are development observations, not independently reviewed semantic verification.
- Keep checkpoint tools disabled by default. Next: matched full and bridge-removed text-only runs, review candidate and final claim support, and distinguish runtime failure from evidence abstention. See [aggregate transcript summary](../results/phase2/checkpoints-full-corpus-student-summary.json).

## Phase 2 matched removal probe — recorded, audit pending

The student supplied four text-only runs. Both removal runs accepted partial unverified drafts after recovering malformed submissions (one dropped finding each); missing co-owner withheld, generic gap present, retained agreement citation lacks Australian origin. None of four runs used checkpoint tools; retain default off. Full baseline second query used Ganfeng from earlier evidence. Source equivalence, full snapshot/control audit and independent review remain open; the baseline trace header is truncated. See [results](../results/phase2/checkpoints-removal-student-summary.json) and [audit instructions](phase2-checkpoints.md). Added read-only control audit and one fictional test; not yet executed. Next verify control corpus, then continue classification and graph coverage without claiming Phase 2 fully passed.

## Phase 2 corpus control audit — passed on student Mac

29 tests passed in 2.13 s. Full 30 documents/196 windows versus control 29 documents/195 windows; only minres-mt-marion removed. No retained document, text or vector changes; embedding settings match and retained vectors are byte identical. See [audit results](../results/phase2/control-audit-student-summary.json). Semantic equivalence review and complete claim support are still pending; Phase 2 is not fully closed.

## Phase 3 automatic topics — exploratory implementation pending tests

Extend the existing statistical topic baseline with versioned learned predictions, snapshot backfill without re-embedding and optional atomic prediction during ingest. The 30 topic labels are AI-proposed, not independently reviewed. Development families are disjoint; materials has no held-out family in this pilot. See [topic guide](phase3-topics.md). Next run regression tests and the local topic pilot, inspect errors and review labels. Transformer fine-tuning remains separate.

## Phase 3 topic pilot — student execution recorded

30 tests passed in 1.94 s; all 30 documents classified and stored. All nine development predictions are operations, accuracy 33.3%, macro F1 0.125 (four labels, materials absent), weighted F1 0.1667. This matches the majority baseline. Keep predictions outside retrieval; labels are AI-proposed and more reviewed source families are required. See [results](../results/phase3/topics-student-summary.json). No transformer fine-tuning has been completed.

## Phase 3 full graph experiment — implementation pending verification

Added all-active-canonical-window NER and structured extraction, resumable per-window cache, reuse on later snapshots with identical configuration, and atomic publication only after complete coverage. Existing selected-window graph unchanged. New fictional regression not executed by assistant. Next run tests and bounded smoke run, then complete extraction and evaluate reviewed examples. Production automatic graph publication on ingestion remains open.

## Phase 3 full graph smoke — student execution recorded

31 tests passed; two batches processed 20/196 windows, reused 10 on second run, 251 cumulative mentions and five proposals all rejected. No new graph generation published. Recorded [measurements](../results/phase3/full-graph-smoke-student-summary.json). Added proposal diagnostics for new cache rows and read-only bounded replay for legacy rejected windows. Grounding criteria unchanged; existing cache retained. Diagnostic test and replay pending student verification. Complete extraction, semantic review, independent metrics and production incremental integration remain open.

## Phase 3 grounding diagnostics — student execution recorded

32 tests passed in 2.20 s. Five legacy rejection windows inspected; four replay proposals rejected for missing bounded span/relation cue and one replay produced no proposal. The assistant reviewed supplied excerpts: anticipated energy services are not a signed supply agreement; construction investment is not ownership; planned facility location is not company location; project commissioning is not a supply agreement. Keep grounding unchanged and resume the existing extraction configuration. See [summary](../results/phase3/graph-diagnostics-student-summary.json). Original rejected proposals unavailable, review not independent, and full extraction/metrics remain pending.

## Phase 3 full graph — student completion recorded

Snapshot 32 generation 5 completed 196/196 windows (20 reused, 176 new), 1707 mentions, 12 grounded candidate assertions, 60 proposals/48 rejected, final batch 333.399 s. Repeat unchanged with zero new inference. BMW–Mt Marion returns two paths with one entity sequence; BMW–Fenix unknown_entity. No shipment provenance implied. See [measurements](../results/phase3/full-graph-student-summary.json). Compare earlier generation 4 explicitly; do not silently union or promote edges. Extraction accuracy and production upload integration remain open.

## Phase 4 claim-assessment ledger — pending verification

Added optional write-once local NLI assessment ledger with run/snapshot/trace binding, canonical citation metadata validation, claim IDs and checksum. All claims remain withheld; contextual verification and publication gate are not completed. Two fictional tests authored, not executed by assistant. Next run regression tests and ledger on earlier real development trace; independently review outcomes. See [ledger instructions](phase4-claim-ledger.md).

## Phase 4 real claim ledger — student execution recorded

34 tests passed in 2.13 s. Real ledger on snapshot 32 assessed two claims, both neutral/insufficient evidence, both withheld. The Australian-origin qualifier lacks cited support; co-ownership is a potential false rejection because date metadata is not passed to NLI. Cause not proven. See [measurements](../results/phase4/claim-ledger-student-summary.json). Fenix returned unknown_entity in both generation 4 and 5, so the earlier inference of a generation-5 regression is corrected: persistent coverage gap. No final verified report yet.

## Phase 4 contextual NLI comparison — implementation pending verification

Added a local diagnostic comparing the same claim against text, canonical publication metadata and expanded source context, plus bounded independent BM25 candidate retrieval at the pinned snapshot/cutoff. All claims remain withheld. No changes to verifier weights or graph extraction. Two fictional tests not executed by assistant. Next run tests and contextual probe; independent alignment and publication gate remain pending. See [instructions](phase4-context-verification.md).

## Phase 4 contextual NLI — student execution recorded

36 tests passed in 1.95 s. Two claims and 14 additional windows assessed in 2.349 s. Agreement remained neutral across variants; ownership changed from neutral to entailment in all three contextual variants. Three raw contradiction candidates, two persist with metadata; exact opposing excerpts not independently reviewed. Both claims withheld. See [measurements](../results/phase4/context-verification-student-summary.json). Added bounded structured contextual alignment with quote checks, pair selection and explicit failure status; no publication. Three fictional tests not run by assistant. Next execute regression and alignment probe; contextual arithmetic, reviewed validation and publication gate remain open.

## Phase 4 alignment probe — student result and indexed variant

39 tests passed in 2.08 s. Four real pairs assessed, all invalid_alignment_quotes, 13 invalid axes. No claims published. See [measurements](../results/phase4/alignment-student-summary.json). Added optional indexed segment selection using exact deterministic slices and side-specific IDs, preserving the free-quote baseline and withholding all claims. Valid segments do not guarantee semantic alignment; coarse granularity and model reasoning remain limitations. Three fictional tests authored, not run by assistant. Next run matched variant and review semantic validity; contextual arithmetic, trusted publication and fine-tuning remain open.

## Phase 4 model capability comparison — student-directed priority

Student challenged compensating for 4B failures by changing output representation. Preserve original free-quote alignment, retain indexed mode only as ablation. Added matched 4B/9B benchmark on real pairs and 12 fictional development stress cases with separate format and relation scores, model digests, latency and residency snapshots. Real semantic review remains pending; fictional labels AI-authored, not independent gold. No model selection or publication. Two new tests not executed by assistant. Next run both models, independently assess semantic quality, then compare investigation and relation extraction; genuine transformer fine-tuning remains mandatory. See [protocol](phase4-model-capability.md).

## Phase 4 model capability pilot — measured

44 tests passed. Matched alignment benchmark: 9B raw fictional 34/45 vs 4B 30/45; quote-valid 33/45 vs 23/45. Both 0/4 valid real pairs; proposition 9B 3/11 vs 4B 5/11. Both misrouted same-period opposing values. Latency 181.659 vs 172.907 s; residency 8.33 vs 4.26 GB (not peak); 9B quantization unspecified. See [results](../results/phase4/model-capability-student-summary.json). 9B candidate, not automatic adoption. Added actual eight-question matched Deep Agents development benchmark with citation coverage proxy and local traces; real answer quality and review pending. Two fictional tests not executed by assistant. No agent behavior or production gate changed. Next evaluate actual investigation capability, then graph and genuine domain training rather than output workarounds. See [protocol](phase4-investigator-model-comparison.md).

## End-to-end model comparison measured; enhanced retrieval candidate

46 tests passed in 2.27 s. Both models 4/8 complete cited sets, 56.25% mean coverage. 9B improves Fenix draft entity attribution, but one deadline and 68.7% greater total runtime. Keep 4B default, 9B candidate. See [results](../results/phase4/investigator-model-student-summary.json). Implemented optional agent-selected RRF tool with source-format scope, exact snapshot/cutoff and existing two-span cap. No question-specific routing; generic metadata and revision guidance included, so this is a bundled capability probe. Two fictional tests authored, not run by assistant. Next test, run matched enhanced 4B, review semantic outcomes, then proceed to actual domain training and independent evaluation. See [protocol](phase4-enhanced-retrieval.md).

## Enhanced retrieval pilot measured; NLI training implementation

48 tests passed in 2.43 s. Enhanced 4B: 5/8 complete sets, 68.75% coverage, zero successful hybrid calls, one tool error. Enhanced 9B: 4/8, 56.25%, one hybrid call and two deadlines. No RRF causal improvement demonstrated. Keep 4B default, enhanced mode optional. See [results](../results/phase4/enhanced-retrieval-student-summary.json). Added actual full DeBERTa gradient training, lexical/pretrained comparisons, encoder tensor change check, local checkpoint and source-family-separated annotation queue with provenance/review gates. Fictional smoke data are not reviewed domain examples. Three new tests and actual training not executed by assistant. Next run smoke and export real annotation queue, then obtain independent review before the domain experiment. See [protocol](phase4-nli-training.md). Publication gate remains withheld.

## Student-directed unified retrieval — adopted design, local validation pending

Consolidated the default adaptive investigator into one retrieval tool: BM25 + dense + bounded automatic graph expansion, RRF, pinned cross-encoder reranking and exact parent-source context. No reindexing or new weights. Legacy modes remain for scientific baselines. Default CLI and UI inherit unified mode; benchmark uses explicit unified flag. Three fictional tests authored, not executed by assistant. Next validate with 4B only under original budgets and inspect real citation quality; NLI training remains pending. See [decision and test protocol](decisions/005-unified-retrieval.md).

## Examination retrieval-control correction

Student identified conflict between always-all default and Requirement B. Default adaptive mode now requires explicit model-selected methods (any nonempty subset of BM25/dense/graph) with shared ranking and parent context. Always-all unified and legacy retained as baselines. No hidden fallback, logs selected and executed methods. Two fictional tests added; local tests and 4B live strategy selection remain unverified. See [ADR 006](decisions/006-agent-selected-retrieval.md).

## Agent-selected contextual retrieval — student result

56 tests passed. 4B selected two distinct combinations across 11 calls; graph three traversals, one complete candidate path returned. 5/8 complete cited sets, 62.5% coverage; 6/8 accepted, two dependent failures and seven tool errors. CSV source recovered, amendment date still wrong. See [results](../results/phase4/adaptive-retrieval-student-summary.json). Added read-only trace audit to separate retrieval availability and citation/submission failure; two new tests unrun. Keep architecture and budgets until diagnosis, then resume NLI training. No independent review or publication.

## Trace audit and narrow transport probe

Actual retrieved coverage 87.5%, cited 62.5%. Both dependent cases retrieved expected groups but failed submission. Fenix repeated searches; Mt Marion six string-array errors and apparent owner confusion. Amended date operative group missing. See [measurements](../results/phase4/adaptive-retrieval-trace-audit-student-summary.json). Optional one-layer JSON array decoding preserves strict draft validation and reference checks. No retrieval or semantic changes. Tests unrun by assistant. Next 4B validation then actual NLI training.

## Phase 4 NLI smoke and annotation workflow

69 tests passed in 3.89 s. Transport probe unchanged: 6/8 drafts, 62.5% cited coverage, 7 errors, zero decoded submissions. Keep optional disabled; do not infer cause from summary. Actual DeBERTa CPU fine-tuning completed six optimizer steps in 4.935 s; encoder digest changed, 141897219 trainable parameters. Fictional test macro F1 lexical .5222, pretrained and tuned both 1.0: no domain improvement. Real annotation queue 141 pending slots (93/24/24). See [measurements](../results/phase4/nli-smoke-student-summary.json). Added optional local 4B training-only suggestions and separate review packets, explicit review/exclusion, canonical assembly validation. Human-authored dev/test, actual independent review required. Two tests not run by assistant; no real domain training or deployment yet. See [protocol](phase4-nli-annotation.md).

## Domain annotation preparation — measured

71 tests passed in 3.16 s. Qwen3.5 4B generated 93 pending training proposals across 31 premises with zero recorded proposal failures in 340.569 s. Development/test slots remain blank (24 each). See [measurements](../results/phase4/nli-annotation-student-summary.json). Actual proposal correctness has not been assessed. Next review training labels, obtain human-authored and independently reviewed development/test examples, assemble and run locked domain training. No additional generation or retrieval changes needed. No domain training or deployment yet.

## Evidence-use replay after published-label training

Preserve ADR 007: optional climate passage BERT, experimental ANLI BERT, agent-selected retrieval. Added matched evidence-only 4B Deep Agents replay on historical adaptive packets with identical source spans and budgets, baseline versus explicit completeness policy. No retrieval or live default changes. Semantic review of requested facts, omissions and unsupported qualifiers pending. Two fictional tests authored, not run by assistant. See [protocol](phase4-evidence-use-replay.md). At least 50 independently verified frozen BMW questions remain outstanding.

## Evidence-use replay measured; source-scoped follow-up

75 tests passed in 5.06 s. Both replay arms accepted 2/2 drafts, cited complete sets in 1/2, and failed the requested other-owner answer. Completeness prompt not adopted. See [measurements](../results/phase4/evidence-use-replay-student-summary.json). Added optional agent-selected source follow-up restricted to previously observed document, selected methods only, original snapshot/cutoff and provenance. No reindexing or default change. Two fictional tests unrun by assistant. Next matched 4B current baseline and source-followup experiment; external NLI transfer and independent 50-question evaluation remain open.

## Source follow-up measured; external verifier transfer

77 tests passed. Current and optional follow-up 4B both 6/8 complete cited sets, 75% coverage, 7/8 drafts. Optional arm recorded zero document follow-up calls and zero graph traversals; no benefit shown, keep off by default. See [measurements](../results/phase4/source-followup-student-summary.json). FinNLI expert test download not verified. Added evaluation-only CLIMATE-FEVER transfer with original publisher labels, frozen ANLI lexical/BERT and released DeBERTa, no new training or publication. Two tests authored/unrun; source download and local evaluation pending. Financial and independent BMW evaluation still open. See [protocol](phase4-climate-transfer.md).

## External transfer measured; frozen BMW evaluation preparation

CLIMATE-FEVER 7675 pairs, 1535 claims; DeBERTa macro F1 .394, unsupported acceptance 1.57%, false rejection 90.68%; ANLI BERT macro F1 .337. Neither publication-ready. See [measurements](../results/phase4/climate-transfer-student-summary.json). Added local reviewed-question validation and [frozen evaluation preparation](phase5-frozen-preparation.md). No independent gold yet, no held-out corpus assembled, no new local tests by assistant. No pytest transcript supplied for transfer commit.

## Reviewed handoff 14 December — first implementation slice

Verified starting branch SHA 76f1334f. Added development facet scorer, before/after reranker span telemetry and provisional live checked query/Streamlit path with one bounded repair and versioned citations. Publication remains withheld pending independently validated BMW policy. Three fictional tests authored, unrun remotely. See [handoff implementation record](decisions/008-reviewed-handoff-first-slice.md) for precise incomplete gates. Step 0 local reproduction and Step 1 private custodian work pending; original exam PDF absent. No promotion or semantic gains claimed.

## Reviewed handoff — live checked lookup measured

Livent query: 21.879 s, 3 model/3 tool calls, 31 fused/reranked candidates, one independent entailment in 743 ms, no repair, zero released facts. See [measurements](../results/phase4/checked-livent-student-summary.json). Added stage-separated evidence coverage and development bank freeze/run/grade/score workflow. Two new fictional tests authored, unrun remotely. Actual reviewed development bank, fresh confirmation families, matched diagnostics, live repair, contextual comparator, publication policy and private evaluation remain open. No Step 0 suite transcript in latest upload.

## Reviewed handoff — live repair measured and paired packet diagnostic

Mt Marion: seven model/seven tool calls, 71.987 s, one live read follow-up and two checked proposals. Same draft digest and neutral/entailment labels; no demonstrated semantic correction. Full claims absent from supplied transcript; no suite output. See [measurements](../results/phase4/checked-mt-marion-repair-student-summary.json). Implemented development-only paired packet diagnostic (production/direct, reviewed minimal/direct, production/structured) with identical checked tools, verifier and budgets. Two fixture tests unrun remotely. Reviewed development bank and fresh families, independent custodian, contextual comparator, publication validation and final evaluation remain open. No live policy change.

## Reviewed handoff Step 1 — fresh development acquisition

Three new development family groups / nine official HTML sources identified: Jetti/Pinto Valley, Pirelli natural rubber, EUDR original and two amendments. Added local acquisition/preflight and exact-offset review packet preparation; ten AI-authored pending development question proposals. No source bytes fetched or ingested by ChatGPT, no independent review or final gold. Two fixture tests unrun remotely. Snapshot 32 remains baseline. New source bytes, extraction review, family audit, ingestion, graph refresh, 30-query target and fresh confirmation families remain open. See [protocol](phase1-fresh-development.md).

## Fresh development acquisition attempt 1

88 tests passed, 5.04 s. Four of nine sources passed initial content preflight; five failed (BMW expected content, Capstone HTTP 403, three EUR-Lex size errors). No manifest created. See [measurements](../results/phase1/fresh-development-acquisition-01.json). Preserve original catalog and validation. Ordinary manual publisher downloads and complete extraction review pending; no new snapshot or graph.

## Automated source acquisition retry

Added explicit same-release alternatives: BMW English article and official PDF, Capstone publisher-linked Business Wire release, original CELEX acts through official CELLAR API. Preserve all earlier files and receipts, actual source endpoint, markers and family IDs; no manifest if any document still fails. Assistant direct byte downloads failed; no local documents acquired/ingested and no validation weakened. Two fixture tests authored/unrun. Source review and new snapshot remain pending.

## Fresh acquisition attempt 2

89 pass/1 fail (optional limitations KeyError), seven of nine preflight passes, all three CELLAR acts acquired. See [measurements](../results/phase1/fresh-development-acquisition-02.json). Fixed metadata default and appended explicitly attributed Jetti excerpt and Capstone archive/syndication candidates; prior receipt paths unchanged. One new provenance test; local validation pending. Raw downloads unavailable to assistant (DNS), source scope and family review pending. No new snapshot.

## Fresh development acquisition — complete preflight

All nine documents prepared locally after resolving Capstone HTML container selection. Exact selector and measured original-byte hash recorded in catalog and [results](../results/phase1/fresh-development-acquisition-03.json). Last measured suite 91 passed in 5.02 s; not rerun. Jetti excerpt and Capstone syndication explicitly attributed. Full extracted-source/family review pending; no ingestion or new graph yet.

## Fresh development source review

AI-assisted inspection of full uploaded manifest/preview: 9 matched IDs/URLs/families/hashes, 14 sections, 120053 characters. See [review](../results/phase1/fresh-development-source-review.json). Operative EUDR dates confirmed in source text; tyre extracts retain minor interface/boilerplate noise. Revised pending question hints to specific phrases and narrowed mine attribution, metric and missing-evidence wording. No raw file rehash, human sign-off, new snapshot, graph or review bank yet. No final gold or runtime changes.

## Fresh development ingestion — snapshot 41

Student verified all nine original source hashes and indexed all nine documents, snapshots 33–41, 161 new chunks. Expected active corpus 39 documents / 357 windows; counts still need confirmation. 91 tests passed in 5.41 s on old checkout 4a098dd6 plus local catalog modification; pull to e230ea3 was aborted due to that catalog. See [measurements](../results/phase1/fresh-development-ingestion.json). Preserve local edit with path-scoped stash before fast-forward, rerun suite. Build full graph for snapshot 41 with existing configuration; previous generation 5 belongs to snapshot 32. Canonical review pack remains pending and must undergo independent review; absence cases require whole-corpus checks.

## Snapshot 41 graph and pending review bank

Synchronized 232ceab; 91 tests passed in 5.20 s. Graph generation 6: 39 documents, 357/357 windows, 196 reused, 161 new, 2752 mentions, 68 proposed/56 rejected/12 unique assertions, 284.26 s. Pending pack 10 questions, zero unresolved hints and zero missing evidence sets. See [measurements](../results/phase1/fresh-development-graph-06.json). No aggregate increase in accepted assertions despite corpus growth; six-predicate schema lacks investment/technology partnership. Added read-only cache-only per-document diagnostic and fixture, not a graph modification. Actual source-level audit, human review and baseline pending.

## Fresh graph proposal audit and scoped relation experiment

92 tests passed (5.03 s) on c8a814d. All 161 fresh windows cached; 153 empty proposals, eight rejected (five supply agreements and three ownership), all bounded-span/cue failures. See [measurements](../results/phase1/fresh-graph-cache-audit-summary.json). Source quotes establish investment/technology partnership/site association rather than these stronger predicates. Generation 6 unchanged. Added read-only additional-predicate pilot for 66 corporate windows, pinned graph/model, exact contiguous quote, conservative cue and uncertainty gate; no publication, alias expansion or score. Ten pending cases/15 positive atoms inspected; candidate compact packets (11 citations across cases) provided locally to student with exact offsets, independent review and absence audit still pending. No new tests executed or pilot results claimed.

## Additional-predicate pilot measured

100 tests passed (5.06 s) on 0150c19. Scope pilot completed 66 corporate windows, zero execution errors and one candidate pending semantic review. See [measurements](../results/phase1/fresh-relation-scope-pilot-01.json). Do not promote: additional-predicate exploration is not a replacement or measured recall comparison, and the full candidate record has not yet been supplied. Generation 6 unchanged. Independent development-bank review and controlled baseline remain separate priorities.

## Scope pilot candidate review and development review workflow

Full pilot output inspected: 65 empty windows, one BMW Group invests_in Jetti Resources candidate with exact quote and entity offsets matching uploaded preview. AI semantic review supports attributed investment, not supply or legal ownership. See [review](../results/phase1/fresh-relation-scope-pilot-review-01.json). No promotion of graph generation 6. Added local-only `development_review prepare/finalize` to validate all candidate citations and inclusion-minimal packets, export complete eligible canonical spans for gap cases, and require explicit independent human decisions bound to packet/case/gap hashes before approved bank generation. No automatic absence or human identity certification. Three fixture tests pending. Controlled baseline follows approved bank.

## Independent development review preparation measured

103 tests passed (4.97 s) on 0ad0ffb. Local review preparation validated ten pending cases and their canonical citations/compact packets on snapshot 41. Complete cutoff-specific gap exports: Jetti delivery question 21 documents/26 spans; rubber achieved-area question 14 documents/19 spans. See [measurements](../results/phase1/fresh-development-review-preparation.json). Actual exported text and independent human decisions pending. No automatic absence certification, approved bank, freeze or agent evaluation. Keep graph generation 6 unchanged.

## AI-assisted development review screening

All four uploaded review artifacts checked: packet/bank fingerprints, 10 case/decision bindings and two gap-export fingerprints match. All 15 positive atom candidates screened; no contrary delivery quantity or achieved-area result located in cutoff-specific extracted text. See [screening](../results/phase1/fresh-development-review-screening.json) and [reviewer guide](fresh-development-reviewer-guide.md). All ten decisions remain pending, zero human approvals. No full-real-world absence claim, private gold, evaluation freeze, model run or graph modification. Latest tests remain 103/4.97 s.

## Streamlit delivery focus

Student requested stopping further fine-tuning and launching the application. Frozen development baseline on c4d3655: 9 accepted drafts, 1 runtime error, 10 cases; measured summary in `results/phase2/fresh-baseline-summary.json`. Preserve original frozen results, no selective rerun or accuracy claim. Student-attested review finalized; private examiner gold, checked comparison and semantic grading incomplete. Added integrated six-page Streamlit workspace, upload helpers and three regression tests; Mac launch and end-to-end UI validation pending. Existing model checkpoints and graph generation 6 retained. No claim all examination requirements are complete.

Student screenshot confirms Streamlit startup, snapshot 41 and graph generation 6. Investigation submission encountered StreamlitWidgetAlreadyInstantiatedError because the form key and result state key overlapped. Fixed by separating form_investigation and result_investigation, plus static regression check. No change to model, retrieval or corpus; successful submission retest pending.


## Repository maintenance

The cleanup branch separates Streamlit navigation from research pages, consolidates conversation listing and reuses the cached verifier for manual checks. Documentation is organized by purpose. Historical measurements remain unchanged. The new checkout has not yet been regression-tested; the latest recorded suite is 153 tests on the pre-cleanup application.
