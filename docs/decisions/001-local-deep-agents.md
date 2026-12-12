# 001. Local Deep Agents orchestration

**Status:** Selected for Phase 0 by the user's decision to adopt the master playbook. See [project status](../../PROJECT_STATUS.md) for measured results.

**Context.** The previous decision record chose a bounded Python controller. The restored master playbook specifies a chief investigation agent using LangChain Deep Agents, an offline Ollama model, typed evidence tools, and trusted publication.

**Decision.** Use `create_deep_agent`, `ChatOllama`, and the local `qwen3.5:4b` tag first. Deep Agents selects actions and manages state. Python owns the fixture, source visibility, report gate, tool allowlist, and limits. Use a thread-local virtual backend and expose one read-only skill. Defer the reviewer subagent until the chief has a working baseline. Retain the playbook's preferred domain-adapted NLI experiment and fallback for later feasibility checks.

**Verification.** Use the locked dependency set and require typed tool calls, a subsequent call that depends on a returned value, evidence removal, invalid argument handling, skill access, and budget exhaustion. Probe whether Ollama's native JSON schema and tool calls coexist on the same installed stack. Use typed tool arguments for report submission.

**References.** [Deep Agents](https://docs.langchain.com/oss/python/deepagents/overview), [harness profiles](https://docs.langchain.com/oss/python/deepagents/profiles), [skills](https://docs.langchain.com/oss/python/deepagents/skills), and [ChatOllama](https://docs.langchain.com/oss/python/integrations/chat/ollama).

## Phase 2 real-corpus runtime

Reuse the bounded harness and open the corpus read-only. Pin the run’s snapshot and any publication cutoff outside the model. The real-corpus tool allowlist covers lexical search, semantic search, reading retrieved evidence and submitting drafts. Use per-run references such as `E1` for the model and retain canonical evidence IDs and offsets in the tool results and reports.

The 4B model repeatedly supplied a result count above the search tool’s limit in early trials. A query-only schema lets the harness bound each search to two passages. Keep the final budgeted turn available for submission so the agent can report evidence gaps. Preserve the 4K Phase 0 context and use 6,144 tokens in Phase 2 to accommodate real passages.

The same draft gate checks citation availability across adaptive and fixed retrieval. It does not infer factual support from an attached citation. Preserve an explicit unverified status until an independent verifier can evaluate the proposed claims against those passages.
