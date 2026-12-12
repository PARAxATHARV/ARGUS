# ARGUS implementation baseline

This is the implementation decision record for the first exam release, dated 12 December 2026. It takes precedence over candidate models, optional components, and Phase 0 framework comparisons in the [v2 playbook](../BMW_ARGUS_MASTER_IMPLEMENTATION_PLAYBOOK_v2.md). Use the playbook for exam requirements, deliverables, and acceptance evidence. The choices below are build defaults. Record actual performance and lock the tested configuration before evaluating the frozen test set.

## Application and data

| Area | Decision |
|---|---|
| Domain | English-language supply-chain intelligence. Focus on publicly reported BMW battery supply relationships, critical materials, and applicable trade policy. Answers use a pinned corpus and an explicit as-of date where needed. |
| Corpus | Start with about 30 connected documents. Use BMW and supplier PDF disclosures, official HTML policy texts and announcements, and USGS structured CSV data. Expand by adding evidence families needed for the planned questions. |
| Parsing | `pdfplumber` for text PDFs, Beautiful Soup with Python's HTML parser for HTML, and the standard-library `csv` module for CSV. Keep PDF pages, HTML sections, and CSV row keys and headers as source anchors. Report scanned PDFs or extraction failures explicitly. |
| Provenance | Record source URL, issuer, publication date, reporting or effective date where applicable, document content hash, access and redistribution status, and duplicate family. Use the existing ignored `data/private/`, `evaluation/frozen/`, and `artifacts/` paths for restricted raw data, frozen labels, and private traces. Publish lawful access instructions and redistributable fixtures. |
| Deduplication | Exact SHA-256 content hashes and word-shingle Jaccard similarity for near duplicates. Generate candidates using five-word shingles and start with a 0.85 similarity threshold. Review a small labeled development sample for threshold calibration. Keep materially revised and conflicting versions independently citable. |
| Storage and upload | One SQLite database for document versions, evidence spans, BM25 postings and statistics, entity relations, embeddings, and ledgers. Stage parsing and model inference before an atomic publish transaction. Pin each investigation to one committed corpus version. An upload adds the new document without re-embedding existing documents. |

Use the [BMW report index](https://www.bmwgroup.com/en/report.html), [EUR-Lex](https://eur-lex.europa.eu/), and [USGS Mineral Commodity Summaries data releases](https://www.usgs.gov/centers/national-minerals-information-center/mineral-commodity-summaries) as corpus starting points. Record permission and provenance per item.

## Retrieval and NLP

| Area | Decision |
|---|---|
| Lexical retrieval | Implement BM25 in Python with inverted postings and positive smoothed IDF. Start with `k1=1.2` and `b=0.75`. Verify with a hand-calculated fixture and incremental statistics tests. |
| Semantic retrieval | `sentence-transformers/all-MiniLM-L6-v2` with precomputed normalized vectors and exact NumPy cosine similarity. Store stable source anchors independently of chunk IDs. Start with 192 MiniLM word pieces per chunk and 32 word pieces of overlap. Enforce the full model-input limit, including special tokens. |
| Relationship retrieval | SQLite adjacency queries over source-backed, directional relations with at most two graph edges per path. Use conservative aliases and expose ambiguity. Return supporting spans and applicable dates for each edge. |
| Retrieval combination | Let the planner choose lexical, semantic, or relationship retrieval, or request a combination. Apply date constraints across the selected approaches. Use reciprocal rank fusion with `k=60` for mixed results and deduplicate by evidence span. Start with five results per selected retriever, subject to the overall evidence budget. |
| Document classification | Train a word TF-IDF and logistic regression topic classifier for ingestion. Keep file format as observed metadata. |
| NER and relation extraction | Use spaCy `en_core_web_trf` on CPU at ingest. Extract a small set of explicit, directed relations from its dependency parses, starting with `SUPPLIES_TO`, `SOURCES_FROM`, `USES_MATERIAL`, and `OPERATES_IN`. Record the original span and any stated time or modality. Audit extracted edges on reviewed examples. |
| Task-specific fine-tuning | Fine-tune `distilbert/distilbert-base-uncased` for query intent. Start with exact, semantic, temporal, relational, dependent multi-hop, and contradiction signals. Use multi-label annotations when signals overlap. Compare with TF-IDF and one-vs-rest logistic regression on identical splits. Feed predictions to the planner as advice. Answerability is evaluated from evidence. |
| Independent verifier | Use pretrained `cross-encoder/nli-deberta-v3-small` on CPU to check atomic claims against cited passages. Read and test the checkpoint label mapping. Independently evaluate it on human-reviewed pairs. Check dates, scope, units, and numeric comparisons in Python after normalization. |

The three core transformer tasks are NER, semantic similarity, and NLI. Query-intent fine-tuning is the single training project. Pin model revisions and record licenses once the native environment and model loading have been checked.

## Agent, report, and runtime

- **Orchestrator.** One bounded Python controller calling local Ollama over HTTP with `httpx`. Qwen proposes the next typed search action or a draft report. It sees evidence returned by prior actions and can use it in the next search. Use Pydantic for schemas and send JSON Schema via Ollama's `format` field. Python validates the responses, owns tool execution, and enforces the deadline.
- **Default model.** `qwen3.5:4b-q4_K_M` for planning and drafting. Start at `num_ctx=4096`, temperature zero, and thinking disabled. Record the exact digest and effective settings. Use `qwen3.5:2b-q4_K_M` for the required size comparison, run as a separate experiment.
- **Starting limits.** One active investigation at a time, at most five model requests and three retrieval rounds, including one targeted repair round, and a 60-second run deadline. A round may combine retrievers. Account for failed calls and bound the total returned evidence and prompt size. Return an explicit partial result or failure on deadline. Treat these limits as values to validate in the first fixture run.
- **Evidence and publication.** Keep immutable claim versions keyed by run and corpus snapshot. Validate citations against returned evidence. Publish supported claims through a gate that accepts claim IDs and reason codes. Render headings, gaps, and uncertainty from templates. Preserve supported parts when another facet is unresolved, and keep evidence insufficiency separate from runtime errors.
- **Contradictions and inferences.** Compare propositions only after aligning entity, metric, time, scope, unit, and modality. For a cross-document inference, retain each premise and verify the link and applicable qualifiers. Mark ambiguous links unresolved or conditional. Represent source claims as reported statements where appropriate.
- **User interface.** Streamlit with upload, investigation, source inspection, and strategy comparison. A CLI invokes the same service for runs and measurement. Save local JSONL traces with call types, returned evidence IDs, verdicts, timings, and stop reasons.
- **Environment.** Target native ARM64 macOS and Python 3.11 in a project environment managed by `uv`. Verify the dependency lock and local weights on the target machine. Run one generator at a time. Fine-tune separately using PyTorch MPS after a forward/backward check, with CPU as the compatibility path. Pre-cache exact model artifacts and test the full app with networking disabled.

The first release excludes Deep Agents and LangGraph, delegation, cross-encoder relevance reranking, a separate graph UI, and cloud services. DeBERTa is used for NLI verification. Exact search remains the live path during the HNSW experiment.

## Sequential evaluation

Keep 30 development queries and 60 frozen test queries with independently checked references and stable evidence spans. Target 50 corpus-grounded questions across exact, semantic, temporal, dependent multi-hop, and contradiction cases, plus five in-scope partial or unanswerable cases and five outside-scope probes. Cross-tag relationship questions using human-reviewed reference edges. Keep about 100 independently reviewed claim–evidence pairs for the final verifier check, separate from threshold calibration and question-level grading.

The primary end-to-end comparison is **fixed decomposition with verification vs. evidence-dependent planning with the same verification**. Both use the same generator, corpus, retriever availability, search budget, and report gate. The fixed plan commits to searches before reading results. Run a single-pass RRF baseline, standalone retrieval measurements for BM25, dense and graph, and a verification ablation on the same saved drafts. Include bridge swap and bridge removal on fixture data, and bridge removal on real held-out questions using separate corpus snapshots. Report evidence-set recall, cited fact recall, citation support, unsupported claim acceptance, false abstention, latency, and observed failure modes.

Run the seven exam optimisation checks sequentially on development data. Change one factor at a time, reusing cached intermediate work where valid. The whole system continues to use one production configuration at a time.

| Required dimension | Comparison |
|---|---|
| Model size | Qwen3.5 4B vs 2B at Q4_K_M, with the same controller, context and tools |
| Chunk size | 192 vs 128 word pieces, with the same overlap and stable source anchors |
| Retrieval depth | Top 5 vs top 10 per retrieval method, with the same final evidence budget |
| Embedding model | MiniLM vs `BAAI/bge-small-en-v1.5`, using each model's documented encoding format |
| Exact vs approximate index | NumPy cosine vs Chroma HNSW on the same snapshot and vectors |
| Context length | 4K vs 8K with the same model and comparable evidence selection |
| Generation latency | Cold and warm runs with prompt-processing, decode, and end-to-end timing |

Make paired comparisons against the baseline. Freeze the final code, configuration, model digests, and corpus snapshot after development measurements and before running the held-out evaluation.

## Build order

1. Implement the native environment check and small fictional fixture harness through the selected controller. Demonstrate a direct answer, an evidence-dependent follow-up, a bridge swap, an absent bridge, and rejection of an invalid citation. Check real model latency and enforce budgets.
2. Pilot about ten real development questions with an independent reviewer. Build a single slice through the three parsers, scratch BM25, dense search, cited report, and evidence inspector.
3. Add relationship retrieval, the fine-tuned intent model, independent verification, and the four examiner actions. Test incremental uploads and recovery.
4. Run the required sequential comparisons, freeze the selected configuration, score the held-out set, and rehearse the offline examiner flow.

## Technical references

- [Ollama local structured outputs](https://docs.ollama.com/capabilities/structured-outputs), [chat API](https://docs.ollama.com/api/chat), [4B runtime tag](https://ollama.com/library/qwen3.5:4b-q4_K_M), and [2B comparison tag](https://ollama.com/library/qwen3.5:2b-q4_K_M).
- [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), [BGE-small](https://huggingface.co/BAAI/bge-small-en-v1.5), [spaCy English pipelines](https://spacy.io/models/en#en_core_web_trf), [DistilBERT](https://huggingface.co/distilbert/distilbert-base-uncased), and [DeBERTa NLI](https://huggingface.co/cross-encoder/nli-deberta-v3-small).
- [SQLite isolation](https://sqlite.org/isolation.html), [Chroma HNSW configuration](https://docs.trychroma.com/docs/collections/configure), [reciprocal rank fusion](https://cormack.uwaterloo.ca/cormack/cormacksigir09-rrf.pdf), and [connected evidence evaluation](https://aclanthology.org/2022.tacl-1.31/).
