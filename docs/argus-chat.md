# ARGUS chat operating guide

Chat is the primary Streamlit page on `main`. Use the existing indexed corpus and installed Qwen3.5 4B. Follow the [launch instructions](../README.md#launch-argus-chat) from the repository root.

## Conversation and evidence

Use **New chat**, **Search conversations** and the recent or archived lists to manage local threads. Rename, archive, restore and delete in **Conversation settings**. Delete requires confirmation and removes the chat's own messages, sources and attachments from the local database. A saved user message without a reply can be retried after interruption. **Regenerate** retries the latest question with the current research controls and preserves the prior corpus and graph pin when available. The response popover uses Streamlit's native copy action.

Chat history is stored under `artifacts/conversations/chat.sqlite3`. Set `ARGUS_CHAT_DB` to an alternate local path for isolated testing. The app uses a private local file, SQLite transactions and foreign keys. A bounded recent history is passed to the agent. Older turns remain accessible through a tool. The agent can save a recap with entity names, dates, source numbers and unresolved points. Retrieved excerpts and observed offsets stay in the citation registry. They can be reopened when prior tool outputs leave the model's context. Earlier answers provide context for follow-ups. Cited research must use eligible evidence observed in the active turn.

General conversation can stream the first reply immediately. Research turns show live status while Qwen gathers evidence and submits cited findings. Long or interrupted turns leave a recoverable saved prompt. The activity view records tool actions and excludes raw prompts and payloads.

| Tool | Purpose |
| --- | --- |
| `search_local` | Choose scratch BM25, MiniLM dense search or hybrid RRF. Set bounded depth, result count and nearby context, opt into reranking, and narrow by document, format or publication date. |
| `inspect_document`, `read_evidence` | Browse canonical anchors and reopen literal source excerpts. Reopen older citation numbers under the turn's current scope. |
| `search_relationships` | Choose the start, optional target, depth and result limit on the matching graph. Edges expose their source and direction. |
| `inspect_attachment`, `extract_entities` | Read chat-only files in bounded page, HTML section or CSV row segments. Extract NER offsets with the installed checkpoint. |
| `search_web`, `read_web_source` | Discover public sources via an enabled provider and inspect eligible pages. Keep provider excerpts and extracted page text distinct. |
| `verify_claim`, `compare_evidence` | Request independent DeBERTa support signals. Compare roles, periods, units, scope and revisions before asserting disagreement. |
| `review_history`, `remember_context` | Recover conversation context or store a concise recap. |
| `submit_research` | Submit cited provisional claims, interpretations, possible conflicts and gaps. Citation identities and scopes are validated by the application. |

Set **Research controls** to Auto, General conversation, Local research, Web search or Deep research. These settings grant capabilities. Qwen still chooses which to use. The baseline uses 6,144 context tokens, eight model calls, 12 tool calls and 90 seconds. Deep research allows ten calls, 16 tools and 120 seconds. Model loading is lazy and installed checkpoints are reused. The web request cap is four for ordinary research, six for Deep research. Tool results are bounded and longer runs may compact earlier tool text in the model prompt. The source registry retains the original excerpt.

## Read claim checks

**Check cited claims** is on by default for research. ARGUS validates citation provenance and batches the exact submitted text against each cited excerpt. It also checks the combined excerpts for findings that cite multiple passages, subject to the verifier's token limit. It reuses assessments for unchanged claim–citation pairs within the turn.

A check appears beside the finding. It distinguishes textual support, insufficient evidence, possible contradiction, mixed signals and a check the verifier could not complete. Qwen gets one opportunity to revisit flagged factual findings when the turn budget allows. It can read more evidence, change the wording, or state the gap. The harness reserves time to submit and, when there is already evidence, can leave a call to correct invalid arguments. If the revision cannot finish, ARGUS can still show the last cited draft and its checks. Use **Regenerate** to run checks on an older reply.

## Add a document

Attach a text-bearing PDF, HTML or UTF-8 CSV using the composer. Up to three attachments totaling 32 MiB can be sent in a turn. Chat files stay linked to your conversation. Scanned PDFs require an external text extraction step. For permanent indexing, select the chat attachment from **Workspace → Upload documents**, supply the required metadata and confirm explicitly. That uses the existing content-addressed ingestion service. The new snapshot gets its own graph build when requested.

## Configure web search

Set one provider in the shell that launches the app. Keep credentials outside Git.

For Brave, follow the [Terminal setup](../README.md#optional-live-web) for `ARGUS_WEB_PROVIDER=brave` and `BRAVE_SEARCH_API_KEY`. When a provider is configured, **Allow web search** starts on beside the composer. The session remembers if you turn it off. Auto lets the same Qwen agent choose whether to search, including one bounded review of a tool-free draft when live web is available. The review can invoke the tool or keep the draft. General conversation and Local research keep web calls disabled. Ask a current question and look for the web search and publisher read in **Research activity**. Brave discovery results last for the current turn. Saved web citations contain excerpts obtained separately from publisher pages. Historical cutoffs use the publication date on the publisher page when available. [Brave Web Search reference](https://api-dashboard.search.brave.com/api-reference/web/search/get) · [Brave API terms](https://api-dashboard.search.brave.com/documentation/resources/terms-of-service)

If a publisher page is slow or unavailable, Qwen can try other relevant search results within the same request budget. **Research activity** shows failed page reads and successful citations. If no eligible page opens, the reply reports the evidence gap.

To enable Tavily, set `ARGUS_WEB_PROVIDER=tavily` and load `TAVILY_API_KEY` from your local secret manager. For self-hosted SearXNG with JSON output enabled, use:

```bash
export ARGUS_WEB_PROVIDER=searxng
export ARGUS_SEARXNG_URL=http://127.0.0.1:8888
```

The example endpoint is operator-owned and can be on loopback. URLs discovered by the model are handled by a separate public-page client. That client prohibits private destinations and cross-scheme downgrades, checks redirect destinations and uses DNS-validated connection addresses. It limits redirects, bytes, time and content types. Provider credentials are sent only to the configured provider and excluded from chat events. The web switch permits relevant queries to leave the machine. Keep it off for confidential text. Provider results and pages may be partial, blocked or undated. With a cutoff, undated or post-cutoff sources are excluded. Publication dates alone cannot establish that the current copy of a page is an archival version.

Use the provider's source link to inspect the original. Repeated searches and page reads reuse a per-turn cache. Live web is optional. If the provider is missing, rate-limited or unavailable, the activity and response display the limitation. [Tavily API](https://docs.tavily.com/documentation/api-reference/endpoint/search) · [SearXNG Search API](https://docs.searxng.org/dev/search_api.html)

## Verify and troubleshoot

```bash
uv lock --check --offline
uv run --offline --frozen --no-sync pytest -q
uv run --offline --frozen --no-sync python scripts/chat-smoke.py \\
  --cases greeting general local company followup missing attachment verification
uv run --offline --frozen --no-sync python scripts/chat-smoke.py \\
  --cases greeting weather web_followup --web
```

The smoke program starts a separate temporary chat database and never modifies the historical corpus. Add `--show-replies` to inspect wording, evidence titles and sanitized events locally. Run the web commands after setting a provider and authorizing public queries. The application can launch without a provider. If Ollama is unreachable, use `ollama list` and restart the service. Prepare model checkpoints once with the relevant `argus prepare-` commands if optional evidence tools report missing resources. When changing a corpus snapshot, confirm the graph generation matches.

## Research limitations

Chat findings remain provisional. DeBERTa estimates whether the text supports the claim. Check the original sources for publication dates, entity roles, actual versus planned events and conflicting evidence. Document climate assessment uses the trained paragraph classifier. Its document-level accuracy remains unmeasured.

Historical evaluation records are unchanged. The ten-case development baseline contains nine accepted drafts and one runtime error. Draft acceptance measures execution. Independent BMW fact-release validation and the examiner's held-out evaluation remain open. See [project status](../PROJECT_STATUS.md).

## Observed acceptance checks

The baseline checkout passed 107 regression tests. The integrated checkout passed 130, including scripted Deep Agents tests, cutoff and citation validation, mocked provider and hybrid workflows, and Streamlit reruns. The local Qwen run on snapshot 41 and graph generation 6 showed these outcomes. The run is a smoke check, with one attempt per listed input.

| Scenario | Observed outcome |
| --- | --- |
| Greeting and general explanation | Both completed via Qwen with zero tool calls. The explanation used the General conversation permission setting. |
| Local evidence | Retrieved Livent's disclosure and cited lithium hydroxide and carbonate. |
| Multi-turn reference | Identified Jetti Resources, then retrieved the source naming the Pinto Valley demonstration when asked about “their technology.” |
| Missing quantity | Returned a gap for the quantity. Review identified an overstrong inference from a forecast. The prompt was revised to distinguish missing evidence from evidence that an event did not occur. |
| Attachment | Reported both CSV rows with separate attachment citations. |
| Verification | Called DeBERTa on request and displayed an advisory assessment under the provisional policy. |
| Current information | Tried web discovery, reported that no provider was configured and cited historical local evidence. |
| Hybrid | Attempted web and local research. The provider was unconfigured and the turn exhausted its tool allowance. A mocked provider returned distinct local and web citations in an automated integration test. |
