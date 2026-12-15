# Architecture

![Data flow overview](assets/architecture.svg)

A single local Qwen3.5 4B Deep Agent selects permitted tools. Python executes operations and enforces permissions, provenance, cutoffs, and resource limits. It does not route questions through a fixed semantic workflow.

## Code map

Paths are relative to `src/argus/`.

| Layer | Modules | Responsibility |
| --- | --- | --- |
| Interface | `app.py`, `ui_components.py`, `research_ui.py`, `assets/styles.css` | Navigation, chat and research pages |
| Chief agent | `chat_agent.py`, `agent.py` | Deep Agents execution, context, completion, revision |
| Capabilities | `agent_tools.py`, `web_search.py` | Local retrieval, graph, attachments, web and evidence checks |
| Conversation | `conversation_store.py` | Transactional messages, attachments, citation identities |
| Corpus | `corpus.py`, `ingestion.py`, `embeddings.py`, `workspace.py` | Versioned documents, anchored text and exact vectors |
| Ranking | `ranking.py`, `unified_retrieval.py` | BM25/dense fusion, optional reranking, context |
| Graph | `ner.py`, `relation_extraction.py`, `full_graph.py`, `relationships.py` | Entity extraction, grounded assertions, build and traversal |
| Verification | `verifier.py` | Pinned DeBERTa and canonical citation checks |
| Research | `investigator.py`, `report_verification.py`, `claim_ledger.py` | Preserved research and reproducibility paths |
| CLI | `cli.py` | Model preparation, ingest, graph, queries and comparisons |

## Workflows

- General conversation: bounded history and message reach Qwen; a normal reply may finish without tools.
- Local research: Qwen selects keyword, dense or hybrid retrieval and optional reranking; graph traversal is a separate capability.
- Web research: public query, provider discovery, eligible publisher excerpts (required for Brave leads), citations.
- Follow-up: previous answers supply context, not evidence; old sources must be reopened under current scope.
- Verification: exact provenance checks, individual and joint claim/excerpt NLI, one bounded revision, retained cited draft if revision cannot finish.
- Ingestion: validated source bytes, anchored parsing, deduplication, embeddings, atomic snapshot publication; graph building is separate.
- Attachment: bounded inspection of chat-only documents; permanent indexing requires explicit confirmation.

Ordinary chat uses a 6,144-token context, eight model calls, 12 tool calls and 90 seconds. Deep research allows ten calls, 16 tools and 120 seconds. Web request caps are four and six respectively. See [operating guide](argus-chat.md) and [chief-agent decision](decisions/008-conversational-chief-agent.md).

## Research modules

Historical import and CLI paths remain stable. Acquisition and review use `fresh_development`, `development_review` and `frozen_review`. Retrieval, graph, alignment and verification diagnostics retain their existing modules. Training uses `public_bert`, `nli_train` and associated dataset tools. Evaluation includes `chat_eval`, `development_facet_eval`, `facet_scoring`, `packet_diagnostics` and benchmark modules.

Climate BERT is an optional inspection feature. The fine-tuned NLI checkpoint is experimental; the live verifier is the pinned pretrained DeBERTa. Exact dense search remains the default; HNSW is a benchmark path. See [research index](README.md) for reproduction protocols.
