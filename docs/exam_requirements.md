# Examination requirements

The course brief governs the submission. This checklist maps its sections 4–6 to the phases of the [master playbook](../BMW_ARGUS_MASTER_IMPLEMENTATION_PLAYBOOK.md).

| Requirement | Planned evidence | Phase |
|---|---|---|
| A. Document processing | PDF, HTML and CSV parsing, classification, duplicate and near-duplicate detection, transformer NER, relationship extraction, metadata, incremental upload | 1 and 3 |
| B. Adaptive retrieval | Scratch BM25 with the mathematics explained, dense and graph retrieval, adaptive selection or combination, temporal and relationship examples | 1–3 |
| C. Transformer NLP | NER, semantic similarity and NLI, one task-specific transformer training run, held-out metrics and baseline | 3 and 4 |
| D. Multi-step retrieval | Actual evidence-dependent follow-up and loss of the dependent finding when the required source and equivalents are withheld | 0 fixture, 2 real corpus, 5 evaluation |
| E. Contradictions and evidence | Distinguish genuine conflicts from differences in scope, entity, time or terminology. Report facts, conflicts, inferences, gaps and uncertainty separately. | 4 |
| F. Response verification | Evidence-supported claims, missingness and abstention, independent verifier evaluation | 4 and 5 |
| G. Resource optimisation | Measured model size, chunk size, retrieval depth, embedding choice, exact versus approximate index, context length and generation latency | 5 |
| Evaluation | At least 50 distinct held-out questions, independently verified references, source evidence, metrics, comparisons, at least one ablation and failure analysis | 5 |
| Submission | Working upload, query, evidence inspection and strategy comparison. Include source, configuration, dependencies, lawful data access, measured results, report and AI-use declaration. | 6 |

Phase 0 evidence comes from fictional fixtures. See [project status](../PROJECT_STATUS.md) for measured runtime checks.

Development evidence for requirement G (exact versus approximate index): [ANN comparison](phase3-ann.md) and [decision](decisions/004-exact-search-default.md). Student execution is recorded; isolated memory, controlled cold timing, full frozen evaluation, other resource dimensions and reproducible committed lock are pending. This does not mark requirement G complete.
