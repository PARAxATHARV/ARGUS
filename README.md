# BMW ARGUS

ARGUS is a local NLP research project for investigating publicly documented supply-chain risks and their potential implications for BMW. It has no affiliation with BMW.

See the [master implementation playbook](BMW_ARGUS_MASTER_IMPLEMENTATION_PLAYBOOK.md) for the design and [project status](PROJECT_STATUS.md) for measured results and remaining exam requirements.

## Launch ARGUS chat

Run from the repository root on Python 3.11. Keep Ollama running in the background. Include `--group training --group ann` in the same sync if you use the optional training and ANN commands. Run `uv run --frozen argus prepare-verifier` once if you still need the local DeBERTa checkpoint.

```bash
git switch main
git pull --ff-only
uv sync --frozen --group ui
ollama list
uv run --offline --frozen --no-sync \
  python -m streamlit run src/argus/app.py \
  --server.address 127.0.0.1 --server.port 8501
```

Open [ARGUS at localhost](http://localhost:8501). Start Ollama from its desktop app or run `ollama serve` in a separate terminal if needed. Install the pinned model once with `ollama pull qwen3.5:4b` if it is missing. Chat and attachment analysis can run before a corpus exists. The local research tools reuse the development database and a matching graph when available. See [development acquisition](docs/bmw-development-corpus.md) for a fresh checkout. Existing users can keep their local corpus and graph.

Use **Chat** for conversation, attached documents and tool-driven research. With **Check cited claims** enabled, ARGUS checks the final wording against its citations using the local DeBERTa checkpoint. The results appear beside each claim. Open **Evidence and citations** to read the passages or **Research activity** to inspect what Qwen did. The **Workspace** menu links to the investigator, evidence, retrieval, graph, uploads and evaluation.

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

## Research and reproduction

- **Runtime fixture** exercises the real Ollama and Deep Agents stack on fictional supply-chain data. Run `uv run --frozen argus phase0 --probe-format` after `uv sync --frozen`. It writes traces under `artifacts/phase0/`.
- **Corpus** covers the [BMW development sources and indexing](docs/bmw-development-corpus.md) and the [small graphite pilot](docs/phase1-corpus.md).
- **Investigator** uses the [CLI and baseline strategies](docs/phase2-investigator.md), [retrieval comparison](docs/phase3-retrieval.md) and [relationship index](docs/phase3-relationships.md). See the [optional HNSW benchmark](docs/phase3-ann.md) for the measured exact-versus-ANN comparison.
- **Training and evaluation** documents the [published-label BERT experiments](docs/decisions/007-published-label-classifiers.md) and [paired chat comparison on reviewed questions](docs/phase5-frozen-preparation.md#compare-chat-verification).
