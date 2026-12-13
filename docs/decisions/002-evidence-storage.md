# 002. Citation anchors and SQLite publication

The Phase 1 corpus uses a single SQLite database. A source publication stores document metadata, extracted spans, indexed windows, lexical postings, and normalized float32 vectors in one transaction. Parsing and embedding finish before that transaction. Source snapshots retain earlier versions. A query pins one snapshot, and exact duplicates can share already-indexed passages when the parser selection and publication date agree.

Evidence IDs depend on the document identity, raw bytes, date, extraction configuration and source anchor. Chunk IDs also include character offsets. Page, section and row locators identify canonical *extracted text*. They are independent of embedding window size. Keep original bytes or a lawfully accessible original version for inspection. Near duplicates are reported using five-token shingle Jaccard overlap at 0.85 and retained so revisions or conflicts remain inspectable.

BM25 is calculated over indexed passages with scratch term frequencies and postings, positive smoothed IDF, and parameters `k1=1.2`, `b=0.75`. Dense retrieval uses pinned [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) and exact NumPy dot products on normalized vectors. The tokenizer windows start at 192 word pieces with 32 overlap. Chroma HNSW belongs to the later approximate-index experiment.

Limitations include text-only PDF parsing, imperfect extraction of HTML or PDF table layouts, and the provisional near-duplicate threshold. The current CLI retrieves evidence passages. Report generation on this corpus comes with the Phase 2 investigator.

## Relationship index generations

Store NER mentions and candidate assertions in derived SQLite tables. Publish each completed build in one transaction with a separate generation tied to the source corpus snapshot. Evidence IDs still point to the existing spans. The investigator fixes the graph generation when the run starts. A later corpus upload or graph rebuild does not replace those rows.

Use agreement-party edges with no directional supplier role, and retain direction for the ownership, operation and location relationships. The graph keeps different qualifiers and conflicting assertions with their own exact source excerpts. Regex checks reject unsupported lexical shapes before insertion. Assertions remain candidates for review. The development build covers selected windows and is explicitly invoked after indexing source documents.
