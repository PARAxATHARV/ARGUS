# Contributing

Use the locked Python 3.11 environment. Work on a branch and submit a focused pull request. Keep semantic decisions in the chief agent; UI code renders, tools execute, storage validates and persists. Prefer clear functions and stable interfaces over code golf.

```bash
uv sync --frozen --group ui --group ann --group training
uv lock --check --offline
uv run --offline --frozen --no-sync pytest -q
```

Run Ruff if installed. Exercise affected Streamlit pages and run the live chat smoke script with local Ollama. Distinguish mocked tests from live tests; report unavailable checks explicitly.

Preserve canonical offsets, source hashes, model revisions, snapshot/graph identity, temporal eligibility, evidence permissions and the provisional release policy. Keep historical failures and experiment configurations reproducible. Never commit private gold, credentials, downloaded source bytes, databases, model weights or full traces. Update [status](status.md) and [AI usage](ai_usage.md) when applicable.
