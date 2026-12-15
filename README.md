# ARGUS

Local, evidence-grounded research for supply chains and sustainability. An independent academic project, not affiliated with BMW.

ARGUS combines a conversational Qwen3.5 4B Deep Agent with local document search, graph exploration, optional web search and independent textual claim checks.

![ARGUS architecture](docs/assets/architecture.svg)

[Architecture](docs/architecture.md) · [Operating guide](docs/argus-chat.md) · [Research documentation](docs/README.md) · [Project status](docs/status.md)

## Quick start

Requires Git, [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com/) and Python 3.11. The reference environment is an Apple Silicon Mac with 16 GB unified memory. First-time dependency and model downloads require internet access and sufficient disk space.

```bash
git clone https://github.com/PARAxATHARV/ARGUS.git
cd ARGUS
uv python install 3.11
uv sync --frozen --group ui
ollama pull qwen3.5:4b
```

Start Ollama using its desktop application or run `ollama serve` in a separate terminal if needed. Confirm with `ollama list`.

```bash
uv run --offline --frozen --no-sync python -m streamlit run src/argus/app.py \
  --server.address 127.0.0.1 --server.port 8501
```

Open [localhost:8501](http://localhost:8501). General conversation and document attachments do not require a prebuilt corpus.

## Enable local research

Prepare the pinned checkpoints once:

```bash
uv run --frozen argus prepare-embeddings
uv run --frozen argus prepare-reranker
uv run --frozen argus prepare-ner
uv run --frozen argus prepare-verifier
```

Acquire the original development documents using the downloader (requires curl). Review source permissions and extraction; publisher access and content may change. Do not circumvent access restrictions.

```bash
uv run --frozen python scripts/fetch-bmw-development.py
uv run --offline --frozen --no-sync argus ingest \
  --manifest data/manifest.bmw-development.jsonl \
  --db artifacts/bmw-development/corpus.sqlite3
```

Follow [additional source preparation](docs/phase1-fresh-development.md) to acquire and review the nine newer records and ingest their generated manifest. A new index need not have the same snapshot number or source bytes as the historical development index. Existing users should reuse their local database.

With Ollama running, build the matching graph:

```bash
uv run --offline --frozen --no-sync argus graph-build --all-windows
```

The build defaults to the latest snapshot. Use `--max-new-windows 10` for a bounded first batch; rerun to resume. Graph publication is separate from ingestion.

## Optional web search

Configure one provider in the shell launching Streamlit. For Brave:

```bash
export ARGUS_WEB_PROVIDER=brave
```

Set `BRAVE_SEARCH_API_KEY` securely in that shell using your secret manager. Never commit credentials. In Auto mode, enable **Allow web search**. Qwen chooses whether to search, and Brave leads must be opened as publisher excerpts before citation. [Provider configuration and privacy](docs/argus-chat.md#configure-web-search).

## Workspace

| Page | Purpose |
| --- | --- |
| Chat | Natural conversation, attachments, follow-ups, local and web research |
| Investigate | Reproducible bounded research investigator |
| Evidence explorer | Canonical passages, entities and optional climate assessment |
| Retrieval comparison | Compare keyword, dense, fused and reranked search |
| Relationship graph | Explore source-backed candidate relationships |
| Upload documents | Validate and permanently index a source |
| Evaluation | Inspect recorded development runs |

Research controls grant capabilities, not a hardcoded intent router. DeBERTa checks final claim wording against exact citations when enabled. Findings remain provisional.

## Development

```bash
uv lock --check --offline
uv run --offline --frozen --no-sync pytest -q
uv run --offline --frozen --no-sync python scripts/chat-smoke.py \
  --cases greeting general local followup attachment
```

Include `--group ann --group training` in the same `uv sync` command for optional experiments. Live smoke tests require Ollama; corpus cases require the prepared index. See [contributing](docs/contributing.md).

| Directory | Contents |
| --- | --- |
| `src/argus/` | Application, agent, NLP tools and research commands |
| `tests/` | Regression and integration tests |
| `scripts/` | Source acquisition and smoke tests |
| `configs/` | Experiment settings |
| `data/` | Manifests, aliases and development fixtures |
| `docs/` | Architecture, instructions, decisions and research history |
| `results/` | Recorded aggregate measurements |

Keep model weights, source bytes, databases, private answers, secrets and traces in ignored local paths. The documented development corpus contains 39 documents and 357 windows; generation 6 contains 12 candidate assertions. The pre-cleanup application passed 153 regression tests. Independent held-out evaluation and fact-release validation remain open. See [status](docs/status.md).
