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

## Launch the local Streamlit workspace

From the repository root with the indexed corpus, local model cache and Ollama running:

```bash
uv run --offline --frozen --no-sync python -m streamlit run src/argus/app.py --server.address 127.0.0.1 --server.port 8501
```

If Streamlit is not installed, first run `uv sync --frozen --group ui` (may require network). Browse http://localhost:8501. The workspace includes investigation, canonical evidence, retrieval comparison, relationship paths, incremental upload and measured development-run display. Uploads add snapshots; graph building is separate, never silently reuse stale graphs. No validated fact-release policy or final examiner evaluation yet.
