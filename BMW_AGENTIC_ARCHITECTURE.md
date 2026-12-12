# BMW Geopolitical Risk Investigation System

## Recommended architecture

Use one bounded investigation agent with three local retrievers and a Python harness. The agent can inspect the evidence, identify a specific gap, and request a follow-up search. The harness validates actions, enforces execution limits, and publishes only claims that meet the evidence checks. Streamlit and the evaluation CLI call the same investigation service.

This proposal consolidates the architecture recommendations from the review of `2.md`. It targets the 2025 MacBook Air with 16 GB unified memory and a 256 GB SSD. The final model and index settings depend on measurements on that machine.

## 1. Ingestion and evidence

- Start with 30 documents across HTML, PDF, and CSV. Expand toward the planned 300–500 documents after the end-to-end path works. Document provenance, permissions, time coverage, and lawful access in the dataset manifest.
- Keep SQLite as the source of truth for document versions, metadata, classifications, entities, relation assertions, and evidence spans. Use PDF page and span, HTML section and span, or a CSV record key as a stable evidence anchor. Associate chunks with those anchors so chunking experiments preserve the gold evidence mapping.
- Perform exact and near-duplicate detection, topic classification, NER, and relation extraction at ingest. Track duplicate and syndicated sources so repeated reporting does not appear to be independent corroboration.
- Store graph edges as extracted assertions with a subject, directed relationship, object, source span, and applicable date. Keep the relation schema small and measure extraction errors separately from retrieval errors.
- Make uploads incremental and idempotent. Publish a document for search only after its metadata, BM25 updates, embeddings, and relationship records are ready. Expose one consistent corpus snapshot to each investigation.

## 2. Adaptive retrieval

Implement three independently testable retrieval approaches.

| Retriever | Role |
|---|---|
| From-scratch BM25 | Exact names, quoted terminology, identifiers, and other lexical matches. Document the BM25 variant and update corpus statistics on incremental ingest. |
| Dense retrieval | Semantic matches and paraphrases. Start with MiniLM and exact NumPy cosine search. |
| Entity and relation graph | Retrieve evidence spans by traversing source-backed relations from entities mentioned or identified during investigation. Limit expansion and retain provenance for each edge. |

Use the fine-tuned DistilBERT intent classifier as a first-pass routing signal. Exact wording, date constraints, relationships, and multi-hop complexity can coexist. Apply validated date constraints independently of the initial retriever choice. Use reciprocal rank fusion (RRF) when merging ranked lists. Keep an all-retriever variant for comparison.

Use a corpus-only investigation interface. Clearly off-topic requests get an outside-scope response. An uncertain request can take a low-cost corpus search. An in-scope question with insufficient evidence gets a scoped abstention or partial answer. Test these cases separately, especially when an in-scope request resembles an unrelated one.

Add a lightweight learned reranker only after the stable RRF baseline. Compare reranking with RRF on the same candidate pool. Treat synthetic source chunks as candidate positives, audit a sample, and avoid treating unjudged candidates as confirmed negatives.

## 3. Evidence-dependent investigation

1. **Retrieve.** Choose an initial search using the query signals. Record the retriever, filters, and evidence IDs. For direct questions, proceed to verification when the first pass supplies sufficient evidence.
2. **Identify a gap.** Track which parts of the question have support. For dependent questions, extract an intermediate entity, event, or date with a source citation. Ask Qwen to propose one focused follow-up that uses that result.
3. **Verify.** Have Qwen propose atomic claims, each with evidence IDs. Check that the IDs resolve to passages available in the run. Assess textual support with NLI and apply deterministic checks where the comparison depends on quantities or dates. Align entity, metric, unit, period, and scope before treating different numbers as a conflict.
4. **Repair or finish.** Search again for a specific missing piece of evidence when the remaining budget allows. Stop when the answer is supported, the search repeats without new evidence, or the budget expires. Render Facts, Conflicts, Inferences, Missing, and Uncertainty from validated records. Retain supported claims in partial answers and explain which part is unresolved.

For the first prototype, allow two planned retrieval hops and one targeted repair. Treat those limits as starting settings and record their effect on quality and latency.

**Example for the demo.** A question asks which policy affected a BMW supplier. Hop one identifies the supplier from a corporate disclosure. Hop two uses the verified supplier identity to search the policy corpus. The answer cites both documents. Removing the supplier evidence and its equivalents should cause the dependent claim to be withheld or marked missing.

## 4. Runtime, evaluation, and development harnesses

| Harness | Implementation |
|---|---|
| Runtime | Use a small Python state machine and typed local actions. Pass a JSON Schema to Ollama and validate arguments, evidence references, and state transitions in Python. Bound tool calls, context tokens, retries, and elapsed time. Treat uploaded text as evidence data. |
| Evaluation | Call the same service as the UI. Save structured traces with model and config version, corpus snapshot, retrieval decisions, evidence IDs, verifier verdicts, timings, and stop reason. Use recorded tool results to replay and diagnose failures. |
| Development | Maintain one architecture specification, a versioned configuration, and one offline smoke-test command. Keep a small redistributable fixture corpus for direct lookup, dependent retrieval, partial answer, contradiction, and incremental upload. |

Test invalid citation IDs, unsupported numbers, malformed output, empty retrieval, repeat searches, interrupted uploads, and unavailable models. Grade citation validity, actual source support, and answer completeness separately. Run the independent verifier evaluation against human-reviewed labels.

## 5. Experiments and exam evidence

The primary experiment asks whether evidence-dependent follow-up improves evidence coverage and cited fact recall at an acceptable latency.

| Variant | What it tests |
|---|---|
| Single-pass RAG | Answer quality from one retrieval pass |
| Fixed decomposition | Effect of multiple searches planned from the original query |
| Bounded investigation agent | Effect of a follow-up whose input depends on retrieved evidence |

Keep the generator, corpus snapshot, retrievers, and evidence budget comparable across variants. Report full evidence-set recall on multi-hop questions, cited fact recall, citation precision and recall, false abstention, tool calls, and end-to-end latency. Show at least one ablation and analyze concrete failures. For evidence-removal tests, remove the required span and its equivalent sources from the comparison. Track which dependent claim disappears or moves to Missing.

- Keep 30 dev queries and 60 frozen test queries. Independently verify the reference answers and relevant source evidence. Record the frozen query and corpus versions.
- Group related events and evidence families before synthetic training generation. Keep final test queries out of prompt, threshold, model, and training-data decisions. Held-out evidence remains searchable in the evaluation corpus, while those evidence families are excluded from supervised synthetic generation.
- Keep a separate human-reviewed claim set for the verifier. Include hard cases with wrong entities, units, periods, and partially supported claims. Test scope, answerability, and operating failures as distinct outcomes.
- Preserve the three transformer tasks: spaCy transformer NER, DeBERTa NLI, and fine-tuned DistilBERT intent classification. Compare DistilBERT with TF-IDF plus logistic regression.
- Submit executable source, pinned dependencies, model configuration, lawful dataset access instructions, verified ground truth, measured results, a reproducible run command, technical report, and AI-use declaration. The offline demo should support incremental upload, unseen queries, evidence inspection, and retrieval comparison.

## 6. MacBook Air configuration

| Component | Starting choice and measurement |
|---|---|
| Planner and generator | Local 4-bit Qwen2.5 1.5B Instruct through Ollama. Compare with 0.5B at the same evidence budget and quantization class. |
| Embeddings | Compare MiniLM with `bge-small`. Keep embedding windows within each model's token limit. MiniLM truncates inputs over 256 word pieces by default. |
| Vector index | Compare exact NumPy cosine with Chroma HNSW on the same corpus and vectors. Measure approximate recall against exact neighbors as well as end-to-end relevance. |
| Chunking, depth, context | Measure each separately on dev queries. Map retrieved chunks back to stable source spans. Record how much context the generator actually receives. |
| Local execution | Batch ingestion work and claim verification. Schedule training and heavier experiments sequentially. Record cold and warm latency, tail latency, memory pressure, and runtime failures. |

Prioritize the required model-size, embedding-model, indexing, chunk-size, retrieval-depth, context-length, and generation-latency experiments. Defer the million-vector stress test and larger generators until the required comparisons and offline demo are complete.

## 7. Build order

1. Build the corpus snapshot, stable citations, from-scratch BM25, and dense retrieval with the 30-document fixture.
2. Implement the shared controller, structured traces, and a simple Streamlit evidence view.
3. Demonstrate a direct lookup, a dependent two-hop answer, and a partial answer through that controller. Demonstrate one evidence-removal case.
4. Add graph retrieval, the fine-tuned intent model, contradiction checks, and independent claim verification. Keep a working baseline at each stage.
5. Run required experiments and ablations on dev data, lock the configuration, then evaluate the frozen test set. Rehearse the offline examiner flow with the chosen local models.

## References

- [Adaptive-RAG](https://aclanthology.org/2024.naacl-long.389/) and [IRCoT](https://aclanthology.org/2023.acl-long.557/) for adaptive and interleaved retrieval.
- [MuSiQue](https://aclanthology.org/2022.tacl-1.31/) for connected multi-hop evaluation and [ALCE](https://aclanthology.org/2023.emnlp-main.398/) for citation evaluation.
- [OpenAI's harness engineering write-up](https://openai.com/index/harness-engineering/) and [Anthropic's agent evaluation guide](https://www.anthropic.com/research/demystifying-evals-for-ai-agents) for enforceable boundaries, traces, and regression feedback.
- [RRF paper](https://cormack.uwaterloo.ca/cormack/cormacksigir09-rrf.pdf) and [Doc2Query paper](https://arxiv.org/abs/1904.08375) for retrieval fusion and synthetic query generation.
- [Numeracy in NLI](https://aclanthology.org/2025.findings-naacl.467/) for the distinction between textual inference and quantity comparison.
- [Ollama structured outputs](https://docs.ollama.com/capabilities/structured-outputs), [MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), and [Chroma index documentation](https://docs.trychroma.com/docs/collections/configure) for configuration details.
