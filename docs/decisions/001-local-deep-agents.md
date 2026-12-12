# 001. Local Deep Agents orchestration

**Status:** Selected for Phase 0 by the user's decision to adopt the master playbook. See [project status](../../PROJECT_STATUS.md) for measured results.

**Context.** The previous decision record chose a bounded Python controller. The restored master playbook specifies a chief investigation agent using LangChain Deep Agents, an offline Ollama model, typed evidence tools, and trusted publication.

**Decision.** Use `create_deep_agent`, `ChatOllama`, and the local `qwen3.5:4b` tag first. Deep Agents selects actions and manages state. Python owns the fixture, source visibility, report gate, tool allowlist, and limits. Use a thread-local virtual backend and expose one read-only skill. Defer the reviewer subagent until the chief has a working baseline. Retain the playbook's preferred domain-adapted NLI experiment and fallback for later feasibility checks.

**Verification.** Use the locked dependency set and require typed tool calls, a subsequent call that depends on a returned value, evidence removal, invalid argument handling, skill access, and budget exhaustion. Probe whether Ollama's native JSON schema and tool calls coexist on the same installed stack. Use typed tool arguments for report submission.

**References.** [Deep Agents](https://docs.langchain.com/oss/python/deepagents/overview), [harness profiles](https://docs.langchain.com/oss/python/deepagents/profiles), [skills](https://docs.langchain.com/oss/python/deepagents/skills), and [ChatOllama](https://docs.langchain.com/oss/python/integrations/chat/ollama).
