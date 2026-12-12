# BMW ARGUS

ARGUS is a local NLP research project for investigating publicly documented supply-chain risks and their potential implications for BMW. It has no affiliation with BMW.

The [master implementation playbook](BMW_ARGUS_MASTER_IMPLEMENTATION_PLAYBOOK.md) governs the design. See [project status](PROJECT_STATUS.md) for completed and pending phase checks.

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

Follow the [public-source pilot instructions](docs/phase1-corpus.md) to prepare the pinned MiniLM model and the PDF, HTML and CSV inputs. The CLI indexes local manifests, compares BM25 with dense retrieval, and resolves a result back to its cited source. The raw inputs and SQLite database stay local.

Use `git pull --ff-only` from the ARGUS checkout to get the latest published changes on `main`.
