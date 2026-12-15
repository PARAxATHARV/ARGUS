# AI-use declaration

## Published-label experiments and code audit, 13 December 2026

At the student’s request, Codex inspected the pushed Git history and exam brief, replayed eight real development traces, selected two publisher-labeled datasets and implemented the split preparation, training, metrics and optional inference paths. Codex ran both BERT experiments locally, compared baselines, verified checkpoint selection, and tested the graph qualifier and citation-provenance fixes. Training and evaluation consumed the publishers’ annotations. Codex also ran the regression suite and a live snapshot-32 investigation. The recorded omission of a joint owner is an inspection of one development example. The external benchmark scores and this inspection do not constitute independent BMW exam answers. See the [experiment and decision record](decisions/007-published-label-classifiers.md).

## 12 December 2026

The student supplied the original BMW ARGUS master implementation playbook and requested that the repository follow it exactly. Codex restored it as the design source, reviewed the dependency APIs, drafted the Phase 0 runtime, fictional fixtures, skill definition, tests, and setup and decision records. Codex ran environment and validation commands on the workspace host. Measured results and open limitations are listed in [project status](../PROJECT_STATUS.md).

The fictional fixture records are AI-assisted development examples. They do not form part of the BMW dataset or independently verified exam evaluation. Student review and annotation sign-off remain pending.

The student reproduced all six live Phase 0 cases on the Mac and supplied the terminal results. Codex corroborated them against the local JSONL trace and implemented the Phase 1 parser, versioned evidence store, scratch BM25, exact MiniLM retrieval, and topic-baseline runner. The three public-source documents were used for development smoke checks. No independent ground-truth verification or exam results are claimed for that pilot.

Codex researched the first BMW lithium source family, checked the original Livent and USGS PDF pages and the IRMA and EU publications, prepared a five-record manifest, and added optional PDF region selection. Codex wrote the development lookup examples and ran the local ingestion, retrieval, date filter and citation checks. The student and an independent reviewer still need to check any annotations used for the frozen evaluation.

## 13 December 2026

The student supplied a local terminal transcript reproducing the five-source retrieval check. After the student approved corpus expansion, Codex researched original publisher and public-sector sources, checked 25 additional HTML selections, and added the downloader and HTML exclusions. Codex ran incremental indexing and baseline development queries on a copy of the student’s local snapshot. The observed ranks, including retrieval misses, are recorded in [project status](../PROJECT_STATUS.md). These development queries and source mappings are AI-assisted and remain outside the frozen evaluation.

The student reproduced the expanded ingestion through snapshot 32. Codex implemented the read-only Phase 2 investigator, the draft and citation gate, the two fixed retrieval baselines and the Streamlit source inspector. Codex ran local development probes, including a separate corpus with required source evidence removed, and inspected the submitted drafts against their excerpts. These runs are development probes. They do not constitute an independent verification or frozen exam evaluation.

The student supplied a direct investigation trace from snapshot 32. Codex added a pinned pretrained NLI check for exact cited passages, checked the student’s saved draft, and wrote changed-claim controls to probe contradiction, unsupported quantities and the distinction between plans and events. Codex tightened the draft instructions for reporting gaps and tested the revised submission budget. The controls are AI-assisted development examples and remain outside the frozen exam evaluation.

The student reproduced the offline NLI check on the Mac and supplied the terminal result. Codex implemented and tested partial submission handling for the Phase 2 investigator. The harness keeps structurally valid cited entries during submission-only turns and preserves the provisional status of the draft.

After the student confirmed their checkout was current, Codex researched and pinned the NER checkpoint, drafted the development alias list, and implemented structured relation candidates, source validation, graph traversal and the investigator’s relationship tool. Codex checked the model output and compared the two-edge Mt Marion example with lexical and dense retrieval. The alias selections and single-question comparison are AI-assisted development examples. Independent review remains pending.

After the student reproduced the graph lookup, Codex implemented reciprocal rank fusion, pinned a local cross-encoder and wrote six development checks with passage matching requirements. Codex measured the four ranking methods on snapshot 32 and recorded the failures alongside the successful cases. The six cases remain outside the frozen exam evaluation.

In a new ChatGPT session the student supplied the playbook and terminal status. ChatGPT recovered the GitHub history and authored the experimental ANN benchmark, fictional regression tests and instructions, after checking Chroma documentation. The Mac-local dependency changes came from the interrupted Codex session. No target-hardware test or real benchmark was executed by ChatGPT in this session; student execution and review are pending. The development cases remain outside frozen evaluation.

The student ran the ANN benchmark and full test suite on their Mac and supplied the terminal transcript (26 passed, Chroma 1.5.9). ChatGPT transcribed the aggregate results, interpreted the limited comparison and recorded ADR 004. Raw per-query JSON and target hardware execution were not independently inspected by ChatGPT. The development cases are not frozen or independently reviewed.

ChatGPT authored optional checkpoint diagnostics and fictional regression tests after reviewing the investigator. The accepted draft contract, resource budgets and existing verification status are preserved. No new test or live experiment was executed by ChatGPT for this change. Student execution remains pending.

The student executed 28 passing tests, all six live Phase 0 cases and two full-corpus Mt Marion runs, supplying terminal output. ChatGPT transcribed the observed counts and timings, inspected cited excerpts and noted the absent origin qualifier and absence of checkpoint use. No frozen labels or raw local trace files were accessed by ChatGPT; independent review remains pending.

Student supplied four matched text-only development runs. ChatGPT recorded observed trace counts and timings, identified missing evidence qualifiers, and authored a read-only control comparison and fictional regression test. The raw local databases and traces were not independently inspected, and the new audit test was not executed by ChatGPT. No frozen labels were accessed.

The student supplied a successful control audit (29 tests passed, byte-identical retained vectors). ChatGPT transcribed the audit, authored provisional topic annotations from existing source descriptions, and extended the statistical classifier, ingestion metadata, backfill and tests. The annotations are not human-reviewed labels and the new implementation has not been run by ChatGPT. Independent review and actual model results remain pending.

Student supplied topic pilot output (30 tests passed, 30 predictions stored, 3/9 correct). ChatGPT recorded the failure, authored a resumable full-corpus extraction cache and fictional tests, and documented limitations. No new graph tests or live extraction executed by ChatGPT; student verification and independent annotations pending.

Student ran 31 passing tests and two real model batches. ChatGPT recorded actual measurements and added proposal-level diagnostics and bounded read-only replay of legacy rejected windows, preserving extraction criteria and cache compatibility. New test not executed by ChatGPT; local review pending.

Student supplied 32 passing tests and the local rejection diagnostic transcript. ChatGPT reviewed the four replay proposals against the provided excerpts, recorded paraphrased assessments and aggregate counts, and recommended retaining grounding rules. No independent human annotations or original legacy proposal reconstruction were performed.

Student supplied full graph execution and search results. ChatGPT recorded actual counts and coverage regression, and authored initial local claim-assessment ledger, CLI integration and two fictional tests. No new tests or local NLI inference executed by ChatGPT; no claim promoted to verified. Independent evaluation remains pending.

Student supplied 34 passing tests, the generation 4 Fenix result and real NLI ledger output. ChatGPT recorded both neutral labels, corrected the earlier graph-regression interpretation, and authored a contextual NLI and independent candidate retrieval diagnostic with two fictional tests. No new tests or NLI predictions executed by ChatGPT; no claim promoted, independent review pending.

Student supplied 36 passing tests and contextual NLI output. ChatGPT recorded actual predictions and authored a bounded local structured alignment diagnostic, quote integrity checks and three fictional tests. No new tests or local alignment calls were executed by ChatGPT; no claim promoted, independent review pending.

Student supplied 39 passing tests and four invalid real alignment outputs. ChatGPT recorded the failure and authored an optional indexed segment-selection variant and three fictional tests, preserving baseline and fail-closed routing. No new tests or live model calls executed by ChatGPT; no claim promoted.

Student explicitly challenged workaround-driven development and requested a larger reasoning model and genuine system improvement. ChatGPT authored a matched 4B/9B capability benchmark, 12 fictional stress cases with provisional axis expectations, two tests and an experiment protocol. No new tests, live inference, independent annotations or model selection were performed by ChatGPT.

Student supplied 44 passing tests and matched real/fictional 4B/9B alignment benchmark output. ChatGPT transcribed results, identified mixed semantic performance and authored end-to-end development investigator benchmark using existing questions plus two previously used dependent questions, two tests and protocol. No new tests, live investigator calls, independent labels or production selection performed by ChatGPT.

Student supplied 46 passing tests and both end-to-end model benchmark transcripts. ChatGPT recorded results, reviewed differences qualitatively, and implemented optional hybrid retrieval with source-format filtering and two fictional tests. No new tests or local investigations executed by ChatGPT; no model adopted or claim verified. Independent review and real fine-tuning remain pending.

Student supplied 48 passing tests and both enhanced retrieval benchmark transcripts. ChatGPT recorded results, authored real local DeBERTa gradient-training code, fictional smoke pairs, source-family annotation export and review validation, and three tests. No training, new tests, human review or scientific domain evaluation executed by ChatGPT. Fictional labels explicitly disclosed; no production model or publication decision changed.

Student requested a consolidated retrieval design and 4B-only evaluation instead of model-selected retrieval algorithms. ChatGPT implemented unified retrieval, graph candidate expansion, learned ranking, parent-source context, tool integration, telemetry and three fictional tests. No local corpus or model execution by ChatGPT; no claims verified. Existing indexes and model checkpoints are reused.

Student identified that automatic always-all retrieval compromises examination agent control. ChatGPT corrected the default to explicit model-selected method subsets and retained the shared service, always-all and legacy baselines. Added telemetry and two fictional tests. No local execution or examination compliance certification.

Student supplied 56 passing tests and actual 4B adaptive retrieval benchmark. ChatGPT recorded results and authored a read-only trace audit plus two fictional tests. No local trace replay, new tests, model inference, independent semantic review or runtime policy changes by ChatGPT.

Student supplied trace audit; ChatGPT recorded results and authored optional strict transport normalization and tests. No local execution or semantic claim correction. Independent review pending.

Student supplied 69 passing tests, negative transport experiment, real DeBERTa smoke training and annotation queue output. ChatGPT recorded measurements and authored local training-only proposal and CSV review workflow plus two tests. No local execution, new labels, independent review or domain fine-tuning by ChatGPT. AI suggestions are pending, not gold.

Student supplied 71 passing tests and successful local preparation output: 93 AI-authored pending training proposals, 31 premises, no recorded failures. ChatGPT recorded aggregate measurements only; no proposal content accessed, no human review performed or claimed. Human-authored development/test and documented review remain pending.

Student directed continuation from published-label training commit 4a30ef5. ChatGPT inspected the current branch and authored a matched evidence-only replay, review protocol and two regression tests. No local inference, tests, independent semantic labels or production selection performed. No raw local data committed.

Student supplied 75 passing tests and four evidence-only replays. ChatGPT recorded negative prompt result and authored optional source-scoped follow-up, two fictional tests and matched protocol. No local execution, exact packet inspection, independent semantic review or production change by ChatGPT.

Student supplied 77 passing tests and two matched 4B source-followup transcripts. ChatGPT recorded negative result, researched external benchmarks, could not verify a downloadable FinNLI expert test set, and authored a CLIMATE-FEVER transfer diagnostic and two tests. No local data download, training, inference, tests or independent BMW review by ChatGPT.

Student supplied external climate transfer results. ChatGPT recorded aggregate metrics and authored local reviewed-question validation/protocol; no gold questions or answers generated, no independent review or local execution. No production verifier change.

Student supplied reviewed implementation handoff (14 December 2026). ChatGPT checked remote branch and authored initial live checked path, development facet scoring, telemetry, tests and scoped record. No local execution, new training, independent review, gold construction or release authorization. Original examination PDF not available.

Student supplied one live checked Livent run. ChatGPT inspected transcript, recorded aggregate result and authored development-only stage scoring and matched runner, two tests and protocol. No gold authoring, independent grading, local execution or publication authorization. No private data committed.

Student supplied partial Mt Marion live checked trace. ChatGPT recorded actual repair with unchanged draft and labels, authored paired packet diagnostics and two fictional tests. No exact claim grade, local execution, new source or reviewer approval claimed. No examiner material accessed or committed.

Student requested continuing the reviewed handoff. ChatGPT inspected public publisher pages, prepared nine source descriptors, ten AI-authored pending development questions, acquisition/preflight and canonical-offset review packet tooling and two fictional tests. No local acquisition, test execution, indexing, reviewer sign-off or private examiner materials. Source extraction and actual dates/checksums must be recorded locally.

Student provided 88 passing tests and partial acquisition results. ChatGPT verified public publisher pages and recorded results and lawful manual acquisition instructions. No local bytes inspected, no checks weakened, no new ingestion or gold review.

Student requested automated acquisition rather than manual downloads. ChatGPT verified public original-release links and CELLAR API documentation, attempted direct byte downloads unsuccessfully, and authored explicit alternative endpoint acquisition with preserved provenance and two fixture tests. No raw publisher files committed or local execution claimed.

Student supplied second acquisition transcript. ChatGPT recorded seven preflight successes and one regression failure; fixed optional metadata handling, researched original link/partner excerpt and same-release Capstone archive/syndication, added provenance test. Direct raw downloads failed DNS. No local execution, semantic approval or corpus modification claimed.

Student supplied Capstone raw-HTML diagnostic and successful extraction/preflight transcript. ChatGPT provided local selector discovery/validation code and recorded the exact working selector and reported metrics. No raw publisher bytes or full preview independently inspected; no new tests, semantic approval or indexing claimed.

Student uploaded prepared nine-source manifest and parsed preview. ChatGPT read both in Python, checked metadata consistency, reviewed extracted text and refined pending development question hints/wording. Recorded aggregate review only; did not redistribute source text, independently verify raw hashes, sign off human review or execute ingestion.

Student supplied raw SHA verification, regression and incremental ingestion results. ChatGPT recorded all nine measured snapshot/chunk counts and the failed pull, explicitly distinguishing old-checkout test execution from current remote state. Recommended path-scoped stash, synchronized tests, unchanged graph extraction configuration and pending review-pack generation. No local execution or independent review claimed.

Student supplied synchronized regression, full graph generation 6 and pending review pack output. ChatGPT recorded metrics and identified unchanged assertion count and predicate coverage limitation; authored read-only cache audit plus synthetic regression test, with no replay, graph writes or acceptance-gate changes. New test not locally executed by assistant. No gold review or promotion claimed.

Student uploaded original graph cache audit, pending canonical questions and empty notes. ChatGPT inspected exact rejected proposals and all 15 positive atom candidates, prepared local pending compact citation packets, and authored a separate read-only additional-relation extraction pilot plus fictional regression cases. Original graph/cache unchanged. No human review, absence certification, measured pilot performance or local test execution claimed.

Student supplied regression and scope-pilot summary. ChatGPT recorded 100 passing tests and one unreviewed candidate from 66 windows, without claiming improved extraction recall or semantic accuracy. Requested exact pilot records for inspection. No runtime, graph or cache change.

Student uploaded complete relation scope pilot JSON. ChatGPT checked all 66 records and the sole candidate's offsets against previously supplied extracted text. Recorded source-attributed investment support without graph promotion. Authored local development review workflow and synthetic approval gate tests. No human approval, database execution, gold freeze or performance claim.

Student supplied regression and local review preparation output. ChatGPT recorded 103 passing tests and the two cutoff-specific document/span counts; no inspection of the newly generated packet bytes, human approval or semantic absence conclusion claimed. Requested local review artifacts for AI-assisted screening prior to independent review.

Student uploaded review-packet, decisions and both gap exports. ChatGPT recomputed canonical hashes, screened positive atoms and searched all eligible exported span text for relevant entity, metric and outcome terminology, inspecting relevant passages in context. Recorded AI-only findings and reviewer guide; no alteration of decisions, human attestation or source-byte redistribution. No local execution or new model results.

Student requested stop fine-tuning and focus on Streamlit. ChatGPT implemented workspace navigation, read-only canonical explorer, real ranking comparisons, graph path browsing and explicit matching-graph rebuild, local content-addressed uploads, evaluation manifest inspection and synthetic upload tests. Recorded baseline terminal measurements with all ten cases, no semantic accuracy claim. No local execution or UI launch verified by ChatGPT.

ChatGPT diagnosed form/result session-state key collision from student screenshot and separated the keys; added an AST regression test for form and stored result key overlap. UI startup observed from screenshot; successful investigation display and new test execution pending.

## 15 December 2026 · Conversational application

The user requested a complete local Qwen and Deep Agents chat product with adaptive tools, persistent dialogue, web sources, chat attachments and the existing research workspace. Codex audited the prior runtime and implemented the chat page, bounded tools, SQLite history/citations, public web adapters, attachment workflow, status display and tests. It retained the historical variants and reviewed the actual initialization and tool events. Early live checks exposed unsupported free-text answers to source-dependent questions, over-searching, and an attachment reply that missed a CSV row. Codex refined the Qwen tool instructions and input schema, added a structured research submission boundary, and let the attachment reader expose adjacent rows within one bounded read.

The baseline suite passed 107 and the integrated suite passed 130. The real Ollama checks exercised greeting, general explanation, indexed retrieval, the Jetti follow-up, missing quantity, attachments and optional NLI. The missing-quantity output gave no fabricated tonnage but inferred absence of commercial shipment from an expected start date. That inference was flagged during review and the prompt now explicitly distinguishes an expected date from proof that no shipment occurred. Live provider-backed search was unavailable without external configuration. Mocked web and hybrid tests exercise those paths and do not establish live search success. The private evaluation, publisher rights, and independent BMW release policy were not certified by these checks.

Codex added the Brave Web Search configuration and turn-local discovery leads after the user demonstrated a successful direct Brave API request. It checked the official REST schema and storage terms, tested provider parsing, publisher cutoff checks and the Streamlit configuration indicator, and ran local Qwen through a simulated search-to-publisher workflow. The user's key stayed in their Terminal environment. No authenticated Brave request was replayed by Codex.

Codex traced the light-mode screenshot to competing CSS and Streamlit color palettes. It configured both palettes through Streamlit, moved the theme selector to the app menu and increased caption readability. A Chrome check switched from a dark browser preference to the app's Light theme and measured text contrast on the citation card, sidebar and composer in both modes. All sampled text exceeded 4.5:1.

Codex reproduced the configured-but-unavailable web behavior in the chat controls. A second test showed that local Qwen could still decline a current question when the tool was offered. The fix exposes the permission beside the composer, remembers the session opt-out and gives Qwen a bounded review of tool-free drafts when web search is available. The local model searched for a current-weather prompt and resolved a follow-up after an earlier denial, then cited simulated publisher excerpts. A greeting completed without a search. The external provider and publisher network responses used fixtures for these checks.

Codex inspected the reported follow-up's saved activity, reproduced publisher timeouts and tested alternate publisher reads and final submission within the existing call budget. The regression tests used fixtures. A separate local Qwen check used simulated Brave discovery and read the actual BMW publisher article. The authenticated Brave result was observed in the student's saved turn.

Codex made DeBERTa checks automatic for the final claims and retained one bounded revision opportunity for Qwen. It reviewed the runtime, citation store, UI and evaluation entry points, removed unused code flagged by the repository-wide static check, and tested the locked environment. The paired development runs used the existing reviewed local questions and published evidence. A failed abstention in the first comparison informed a tighter submission prompt. The runs produced no new training labels and do not establish BMW holdout accuracy.

Repository maintenance: ChatGPT extracted the research pages into named UI functions, consolidated conversation navigation, reused the cached verifier, relocated root planning records and added setup and architecture documentation. Historical research and model settings remain unchanged. No local test run was possible in the connector environment.
