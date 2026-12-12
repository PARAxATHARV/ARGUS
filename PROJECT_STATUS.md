# Project status

## Phase 0 passed on the fictional fixture suite

The [master implementation playbook](BMW_ARGUS_MASTER_IMPLEMENTATION_PLAYBOOK.md) is the current design. The [Deep Agents decision](docs/decisions/001-local-deep-agents.md) records the runtime boundary. Phase 1 and the real BMW corpus remain pending. The frozen evaluation set has yet to be constructed.

### Verified environment

- ARM64 Mac on macOS 15.6 with 16 GiB unified memory and approximately 31 GiB free when checked.
- Python 3.11.16, Ollama 0.40.21, Deep Agents 0.7.49 and LangChain Ollama 1.2.0. See the [dependency lock](uv.lock) and [fixture config](configs/phase0.toml).
- The tests used local `qwen3.5:4b`, digest `7f3251fa6878a78a606bcb3c074283306e5ad2ea411a7774a9dd98a4bc7f2d13`, with 4K context and temperature zero. The effective tool list was `lookup_record`, `read_evidence`, `read_file`, and `submit_report`. Skill reads were limited to the virtual fixture skill.

### Measured checks

`uv run --frozen --offline --cache-dir artifacts/uv-cache pytest -q` passed **6 tests**, including malformed arguments, unseen citations, incorrect quotes, deadline enforcement, and evidence ordering. The live `argus phase0 --probe-format` run passed **6 of 6 fictional cases**.

| Live case | Observed outcome | Elapsed |
|---|---|---:|
| Direct | Published one cited fixture record | 4.16 s |
| Dependent | The ALDER-17 record supplied CINDER-Q79 for the next lookup. Both records were cited. | 6.61 s |
| Alternate dependent | The BIRCH-24 record supplied EMBER-K42 for the next lookup. Both records were cited. | 5.36 s |
| Bridge removed | Published explicit missing evidence with zero citations | 9.35 s |
| Skill | Loaded the read-only virtual skill and published a cited result | 7.01 s |
| Tool budget | Stopped with no published report | 1.24 s |

The verified JSONL trace is local at `artifacts/phase0/phase0-bd24e6ef1cb2437bb48bdac11b1e9a51.jsonl`. A pull provides the fixture and command to reproduce the experiment.

Early runs exposed premature prose responses and repeated missing-key lookups. The verified run uses a narrower report schema and one bounded nudge to submit if the agent tries to end without a report. The missing-bridge case still issued several unsuccessful lookups. In the native JSON Schema probe, this installed model/adapter did not return a tool call. The working agent uses native tool calls with typed arguments and a Python publication gate. These are fixture observations from one passing run. Production reliability, server-side cancellation and domain verification remain to be tested.

### Next phase

Phase 1 starts with lawful, connected documents and a manifest. Build the three parsers, stable source anchors, incremental storage, and scratch BM25 and exact dense retrieval against that corpus. No real data, training results, or evaluation metrics are included in the Phase 0 commit.
