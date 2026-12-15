# BMW ARGUS

ARGUS is a local NLP research project for investigating publicly documented supply-chain risks and their potential implications for BMW. It has no affiliation with BMW.

The [master implementation playbook](BMW_ARGUS_MASTER_IMPLEMENTATION_PLAYBOOK.md) governs the design. See [project status](PROJECT_STATUS.md) for completed and pending phase checks.

For BERT fine-tuning, use the [published-label training guide and model audit](docs/decisions/007-published-label-classifiers.md). It covers existing expert-labeled disclosure data, three-way NLI, validation-only checkpoint selection, held-out results and commands for both checkpoints.

## Run the Phase 0 fixture

Use Python 3.11, `uv`, and a running local Ollama process with `qwen3.5:4b` available. From the repository root:

```bash
uv sync --frozen
uv run --frozen pytest -q
uv run --frozen argus doctor
uv run --frozen argus phase0 --probe-format
```

The fixture uses fictional supply-chain records. The command exercises the actual Deep Agents and ChatOllama stack and writes JSONL traces to `artifacts/phase0/`. Run `uv run --frozen argus phase0 --case dependent` for one dependent lookup. The full ARGUS corpus and UI are later phases.

## Run the Phase 1 retrieval pilot

Follow the [BMW development corpus instructions](docs/bmw-development-corpus.md) to acquire and index 30 source documents and reproduce the supplier lookup. The [graphite pilot](docs/phase1-corpus.md) provides a smaller introductory example. Both use the same local CLI and pinned MiniLM model. Raw inputs and the SQLite databases stay local.

## Run a Phase 2 investigation

Use `uv run --offline --frozen argus query --question 'What lithium products did Livent agree to supply BMW?'` after preparing the BMW corpus and local Ollama. The investigator returns a cited, unverified draft. See the [Phase 2 guide](docs/phase2-investigator.md) for a dependent example, the fixed and single-pass baselines, and the optional Streamlit source inspector.

## Build the Phase 3 relationship index

The [relationship retrieval guide](docs/phase3-relationships.md) shows how to index entity mentions and candidate relationships, inspect graph paths with exact source excerpts, and let the investigator choose graph search.

The [retrieval comparison guide](docs/phase3-retrieval.md) covers lexical and dense fusion, optional local reranking and passage coverage checks.

The active development branch is `phase2/partial-checkpoints`. Run `git switch phase2/partial-checkpoints` and `git pull --ff-only` to use the audited implementation.

## Optional ANN development benchmark

See [exact versus HNSW](docs/phase3-ann.md) for the student-run comparison and reproducibility instructions. Exact NumPy is retained as the default. To retain Streamlit when installing the optional ANN group, use `uv sync --frozen --group ann --group ui` once the validated dependency changes are committed.

### Default agent-selected contextual retrieval

The agent explicitly selects BM25, dense, graph or any combination in one tool; selected results share learned reranking and parent context. Always-all unified retrieval and legacy separate tools remain available for comparison. See [architecture decision and 4B validation](docs/decisions/006-agent-selected-retrieval.md). No corpus rebuild is required.

## Launch ARGUS chat

Run from the repository root on Python 3.11. Install the UI group once. Include `--group training --group ann` in the same sync if you use the optional training and ANN commands. Keep Ollama running in the background.

```bash
git switch phase2/partial-checkpoints
git pull --ff-only
uv sync --frozen --group ui
ollama list
uv run --offline --frozen --no-sync \
  python -m streamlit run src/argus/app.py \
  --server.address 127.0.0.1 --server.port 8501
```

Open [ARGUS at localhost](http://localhost:8501). Start Ollama from its desktop app or run `ollama serve` in a separate terminal if needed. Install the pinned model once with `ollama pull qwen3.5:4b` if it is missing. Chat and attachment analysis can run before a corpus exists. The local research tools reuse the development database and a matching graph when available. See [development acquisition](docs/bmw-development-corpus.md) for a fresh checkout. Existing users can keep their local corpus and graph.

Use **Chat** for conversation, attached documents and tool-driven research. **Research controls** set tool permissions and preferences. The **Workspace** menu retains the investigator, canonical evidence, ranking comparison, graph, permanent uploads and recorded development measurements. For the source-backed answers, open **Evidence and citations**. **Research activity** shows the actual tools, calls and completion reason.

Choose **System**, **Light**, or **Dark** from the theme control in the top-right app menu.

### Optional live web

For Brave Search, run this in the same Mac Terminal tab that launches Streamlit. Paste the key at the hidden prompt. If you already exported `BRAVE_SEARCH_API_KEY` in that tab, set only the provider.

```zsh
export ARGUS_WEB_PROVIDER=brave
read -rs 'BRAVE_SEARCH_API_KEY?Brave Search API key: '
printf '\n'
export BRAVE_SEARCH_API_KEY
```

Launch ARGUS with **Auto** selected. When a provider is configured, **Allow web search** beside the composer defaults on and Qwen chooses whether the question needs it. Turn the switch off for private chats. General conversation and Local research keep web calls disabled. Brave finds candidate pages, and ARGUS opens the publisher page before citing it. See [.env.example](.env.example) and the [operating guide](docs/argus-chat.md#configure-web-search) for Tavily and SearXNG setup.

### Verify your checkout

```bash
uv run --offline --frozen --no-sync pytest -q
uv run --offline --frozen --no-sync python scripts/chat-smoke.py \
  --cases greeting general local followup attachment
```

See the [chat operating guide](docs/argus-chat.md) for the architecture, tool inventory, measured acceptance checks and current research limits. [Qwen and Deep Agents architecture decision](docs/decisions/008-conversational-chief-agent.md)
