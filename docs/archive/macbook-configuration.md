# BMW NLP Project - MacBook Air Configuration

## Target hardware

- MacBook Air (2025)
- 16 GB unified memory
- 256 GB SSD
- Fanless Apple Silicon architecture

## Recommended final configuration

| Component | Recommended choice | Reason |
|---|---|---|
| Generation and query decomposition | Qwen 2.5 1.5B, 4-bit quantised, through Ollama | Small enough for dependable local use on 16 GB memory |
| Default embedding model | MiniLM | Fast, small, and sufficient for the dense-retrieval baseline |
| Embedding comparison | `bge-small` | Suitable optimisation comparison without large-model memory use |
| Intent classifier | Fine-tuned DistilBERT | Meets the transformer fine-tuning requirement at manageable cost |
| NER | spaCy transformer model | Run in batches during ingestion, not repeatedly at query time |
| Exact vector search | NumPy cosine similarity | Clear exact-index baseline for experiments |
| Approximate vector search | Chroma/HNSW | Provides the required approximate-index comparison |
| Initial chunk size | 512 tokens | Good starting balance; compare 256, 512, and 1024 experimentally |
| Initial retrieval depth | top-k = 5 | Compare 3, 5, and 10 experimentally |

## Do not make Qwen 7B a live-demo requirement

Qwen 7B may load in 4-bit form, but it is not a dependable everyday choice on a fanless MacBook Air with 16 GB unified memory. It can be slow, create memory pressure, and interfere with other processes.

If storage and time allow, run Qwen 7B once as an optional benchmark. Record its quality and latency, but use Qwen 1.5B as the final demo model unless measurements clearly justify a different choice.

## Memory and training guidance

- Run only one large model-intensive process at a time.
- Fine-tune DistilBERT with batch size 4-8 and short input sequences.
- Use Apple Metal/MPS acceleration where supported by PyTorch.
- Save checkpoints sparingly and remove failed or obsolete checkpoints.
- Run spaCy NER and relation extraction while ingesting documents, then store results in SQLite.
- Avoid holding raw documents, embedding models, a local LLM, and a fine-tuning process in memory at the same time.

## Storage rules

- Keep at least 50 GB of SSD space free.
- Track the size of Ollama models, Hugging Face caches, Python environments, Chroma data, raw PDFs, and checkpoints.
- Prefer a 300-500 document corpus. This is sufficient for the examination and keeps the project fast and manageable.
- Avoid Docker unless it is necessary; it adds storage and memory overhead without providing much benefit for this project.

## Experiment strategy

Run experiments sequentially, not concurrently:

1. Retrieval experiments: BM25, MiniLM dense retrieval, and RRF hybrid retrieval.
2. Indexing experiments: NumPy exact search versus Chroma/HNSW.
3. Embedding experiments: MiniLM versus `bge-small`.
4. Chunk size and top-k experiments.
5. Generator experiment: Qwen 1.5B; Qwen 7B only if practical.
6. Final evaluation with the selected configuration.

## Practical rule

The target is a stable, reproducible application that works during the live examination. A small model with measured results is better than a larger model that makes the application slow or unreliable.
