# BMW Geopolitical Risk Investigation System - Implementation Roadmap

## Recommendation

Keep the BMW geopolitical-risk topic, but build a smaller, reliable system first. The goal is to satisfy every examination requirement with the simplest implementation that genuinely works, then add refinement only after evaluation is running.

## 1. Minimum viable system

Build the following end-to-end before adding optional features:

- **Dataset:** 300-500 documents across HTML news articles, BMW PDF reports, and CSV or RSS data.
- **Metadata:** Store source, publication date, document type, licence/provenance, entities, document ID, and chunk ID in SQLite.
- **Retrieval:**
  1. BM25 implemented from scratch.
  2. Dense retrieval using MiniLM embeddings.
  3. Hybrid retrieval using Reciprocal Rank Fusion (RRF).
- **Routing:** A simple rule-based query router. It should route exact terminology to BM25, semantic questions to dense retrieval, and combine methods when appropriate.
- **Interface:** A Streamlit app that supports document upload, unseen queries, and inspection of cited evidence.

Do not treat the entity graph as a fourth retriever. Use entities and relationships as metadata filters for relational queries.

## 2. Required transformer tasks

Implement exactly these three tasks first:

1. **Named entity recognition:** spaCy transformer model.
2. **Natural language inference / contradiction detection:** pretrained DeBERTa NLI model.
3. **Intent classification:** fine-tuned DistilBERT, compared with TF-IDF plus Logistic Regression.

For intent classification, define the intent labels, annotation guidelines, data volume, and train/dev/test split before training. Do not add additional transformer tasks until these three are evaluated.

## 3. Reasoning and verification

- Use a small local Qwen model, such as Qwen 1.5B through Ollama, for query decomposition and final response generation.
- Avoid making Qwen 7B a runtime requirement. Benchmark it only if the available hardware supports it reliably.
- For multi-hop questions, decompose the query into sub-queries, retrieve evidence for each, and combine the cited evidence.
- Split the generated response into claims.
- Use NLI to mark each claim as supported, unsupported, or partially supported by its evidence.
- Re-retrieve when a claim lacks support; abstain when no adequate evidence is found.

## 4. Evaluation: do this early

Create the evaluation data before tuning the system.

- Create **30 development queries** for implementation choices, router rules, thresholds, and optimisation.
- Create and freeze **60 final test queries** before tuning. Do not use them to select models or thresholds.
- Ensure the final set includes at least:
  - 15 multi-hop queries;
  - 10 contradiction-focused queries;
  - 10 unanswerable queries.
- Store each query's gold answer, required source document/chunk IDs, category, and annotation notes.
- Keep training, development, and final-test annotations separate.

Use retrieval metrics (Recall@k, MRR, nDCG), answer/claim support metrics, contradiction F1, citation correctness, abstention precision/recall, latency, and memory usage.

## 5. Acceptance criteria to keep

- All three source types ingest successfully and retain complete metadata.
- Incremental upload adds a document without rebuilding the complete index.
- The from-scratch BM25 implementation agrees with a reference implementation under the same tokenisation and tie-breaking rules.
- The intent model is evaluated against TF-IDF plus Logistic Regression.
- Multi-hop evaluation demonstrates that removing a required document reduces answer quality.
- The verifier is tested on its own labelled claim set, separate from ordinary answer evaluation.
- The app lets an examiner upload a document, ask an unseen query, inspect evidence, and compare retrieval methods.

## 6. Router evaluation adjustment

Do not require the router to beat every individual retriever on every query type. BM25 should naturally be strongest for exact terminology, while dense retrieval may be strongest for semantic queries.

Instead, report aggregate results and per-query-type results. The router should either improve overall quality compared with a fixed-retriever baseline or show a clear advantage on the query types it is designed to handle.

## 7. Build order

1. Ingest 30 documents and store metadata/chunks.
2. Implement BM25, dense retrieval, and RRF hybrid retrieval.
3. Build the Streamlit evidence-viewing interface.
4. Create development and frozen final evaluation sets.
5. Add the router and run retrieval evaluation.
6. Fine-tune and evaluate the intent classifier.
7. Add NER, relation extraction, contradiction analysis, and source-cited answer sections.
8. Add query decomposition, multi-hop evaluation, verification, and abstention.
9. Run optimisation experiments, ablations, and final evaluation.
10. Write the report from measured results only.

## Principle

A smaller application that works end-to-end, has real measurements, and can be defended clearly is stronger than a larger system with incomplete or unverified features.
