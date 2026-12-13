# Published labels for BERT classification and the ARGUS model audit

## Decision

Use the publishers’ existing labels for two distinct predictions. A compact BERT classifies climate-related paragraphs in corporate disclosures. A second copy classifies the relationship between an evidence passage and a proposed claim. The climate model is available for source inspection. The NLI candidate is available for comparison with the existing verifier. Neither prediction controls which documents the investigator can search. The annotation queue and fictional smoke test are historical experiments.

The local BERT has two encoder layers and hidden size 128. Both experiments train the entire encoder and a fresh classification head on CPU. The model and tokenizer revision, changed encoder tensor hashes, split fingerprints, validation curves, confusion matrices and class-level results are recorded in the [experiment record](../../results/phase4/published-label-classifiers.json). See [Google’s compact BERT models](https://huggingface.co/google/bert_uncased_L-2_H-128_A-2).

## What was implemented and pushed

The audit started at `a87b6f1` on `phase2/partial-checkpoints`, 24 commits ahead of `main` at `2012f91`. The table distinguishes recorded development experiments from the current replays.

| Component and commit anchors | Evidence | Decision |
|---|---|---|
| Ingestion and retrieval through `2012f91` | Snapshot 32 contains 30 development documents and 196 windows. Parsers, versioned SQLite evidence, publication cutoffs, BM25 and dense retrieval work. MiniLM encoding and cross-encoder reranking use released weights. | Keep stable evidence IDs and offsets. Thirty documents cover a development pilot. The UI currently exposes querying and inspection, while ingestion uses the CLI. |
| Exact versus HNSW, `ef1e124`–`f4b6b42` | The ANN pilot reproduced exact neighbors on this small index. ANN search incurred client overhead and depended on an optional package. | Keep exact search in the live flow. Retain the ANN branch of the experiment for scale measurements. |
| Candidate checkpoints and removal tests, `5c7bc26`–`ca49da2` | The removal control preserved retained vector bytes. It removed a source document. The control traces still leave uncertainty about equivalent evidence and claim completeness. | Keep checkpoints optional. Count missing dependent findings and erroneous extra qualifiers separately. |
| Document topics and extraction, `ac8dba3`–`efc255a` | The provisional four-topic classifier predicted operations on 9/9 development documents. Materials had zero validation examples. Generation 5 covered 196 windows and grounded 12 of 60 proposals. The Fenix endpoint was absent. | Retire those topic labels from the training strategy. Retain graph provenance and missing-path reporting. Grounding counts measure coverage, not relation precision. |
| Verifier and alignment diagnostics, `efc255a`–`43186cb` | Supplying source metadata changed one ownership assessment. Both generator sizes produced zero quote-valid alignments on four real pairs in the recorded comparison. | Keep NLI passage-level. Preserve dates, entity roles and joint ownership in source evidence. Document-level conflict resolution remains open. |
| Model, tools and retrieval, `b25bc3d`–`be44265` | 4B and 9B each produced complete cited evidence sets for 4/8 questions in the matched initial investigation. 9B took longer. Replaying all eight adaptive 4B traces against SQLite recovered 7/8 complete retrieved sets and 5/8 complete cited sets. The optional JSON-array transport trial decoded zero submissions. | Keep 4B and agent-selected BM25, dense or graph methods. Keep 9B, forced fusion, transport repair and checkpoints as explicit ablations. The largest observed loss after successful retrieval was in using and citing the evidence. |
| Fine-tuning and annotation, `90845c3`, `b95ffe2`, `a87b6f1` | Six DeBERTa optimizer steps demonstrated that training worked on fictional examples. The queue produced 93 proposed training rows and 48 pending validation/test slots. It supplied no independently labeled BMW benchmark. The historical trainer saved the final epoch and scored baseline test predictions before model selection. | Use the two published datasets below. The legacy trainer now restores its best validation checkpoint and scores test predictions after selection. A two-epoch smoke replay selected the first tied epoch. |

The live retrieval fix preserves graph assertions when the same window also ranks in text search. Previously, fusion kept the first copy and could discard polarity, modality, direction and time attached to a graph assertion. Draft checks now validate the citation’s issuer-facing title, URL, publication date, document ID and anchor alongside its hash, offsets and text. CLI, UI claim checks and the ledger share that provenance check.

In a new live snapshot-32 query about BMW, Ganfeng and Mt Marion, 4B chose BM25 and graph search, received one complete candidate path and produced a cited draft. It omitted MinRes as joint owner even though the cited passage explicitly named both owners. Both verifiers assessed the ownership wording as insufficiently supported. This demonstrates tool and citation transport and identifies a remaining generation error. It measures one query, with no estimate of an overall quality gain.

## Dataset choice and split integrity

| Prediction | Labels and provenance | Train / validation / test actually used |
|---|---|---:|
| Climate-related disclosure paragraph | ClimateBERT experts labeled corporate annual and sustainability report paragraphs as climate-related or other. Publisher revision `6a4f150`, CC BY-NC-SA 4.0. | 1,036 / 257 / 400 |
| Claim versus evidence | ANLI v1.0 round 1, Wikipedia contexts, human-written hypotheses and human labels for entailment, contradiction and neutral. We read the publisher’s `label` field. Publisher dev/test have additional human verification. CC BY-NC 4.0. | 6,000 / 692 / 1,000 |

Keep the original test partitions. For climate detection, carve a seeded stratified 20% validation split from publisher training. For both tasks, prioritize test, then validation when removing overlapping contexts. Check normalized text equality and Jaccard similarity of word 5-grams at 0.8. Deduplicate identical normalized pairs within each split. The climate split lost seven near-duplicate rows. ANLI lost 308 validation and 10,682 training rows to shared contexts, then 16 repeated training pairs. Sample 6,000 of the 6,248 eligible training pairs without using their labels. The release lacks issuer IDs for the climate paragraphs. Paragraph separation cannot establish issuer- or report-level independence. [ClimateBERT dataset card](https://huggingface.co/datasets/climatebert/climate_detection) · [ANLI release and annotation protocol](https://github.com/facebookresearch/anli)

The four original BMW topic labels mix document subject, business activity and source type. The public climate task supplies a narrower label with a clear meaning. It does not validate the four-topic taxonomy or train a whole-document business classifier. ANLI measures sentence-pair inference under adversarial general-language conditions. ContractNLI annotates hypotheses over whole contracts, so assigning its document-level neutral label to one retrieved paragraph would change the target. FinNLI provides a closer financial evaluation setting, but its training pairs are generated with Llama. [ContractNLI annotations](https://stanfordnlp.github.io/contract-nli/) · [FinNLI paper](https://aclanthology.org/2025.naacl-findings.257.pdf)

## Training, metrics and fitness for use

Fit the vocabulary and TF-IDF classifiers on training only. Compare majority, ordinary and class-balanced logistic regression, BERT, and the released DeBERTa for NLI. BERT uses AdamW, learning rate 0.0002, batches of 16, three epochs, seed 42 and four CPU threads. Select by validation macro-F1 with the earliest epoch winning ties. Both tasks selected epoch 3. Evaluation loads the stored weights, verifies their hashes and the split fingerprint and writes one report per run. NLI rejects overlength pairs. Climate applies the first 512 WordPieces including special tokens. One training and three test paragraphs were clipped.

| Held-out metric | Majority | TF-IDF | Balanced TF-IDF | Fine-tuned BERT | Released DeBERTa |
|---|---:|---:|---:|---:|---:|
| Climate macro-F1 | .444 | .494 | .774 | **.909** | — |
| ANLI macro-F1 | .167 | .376 | **.405** | .375 | .305 |
| ANLI unsupported examples called entailed | 0.0% | 36.5% | 35.4% | **45.9%** | 25.5% |
| ANLI entailed examples rejected | 100% | 47.6% | 49.7% | 46.4% | 77.5% |

Macro-F1 gives each class equal weight. On climate, always predicting climate-related already gives 80% test accuracy. BERT correctly identified 299/320 climate paragraphs and 76/80 other paragraphs. Positive-class average precision was .993. This supports a source-inspection tag. In a BMW transfer probe it also labeled the Livent supply-agreement excerpt climate-related despite the absence of an explicit climate statement. Leave retrieval eligibility independent of that tag.

BERT called 306/666 neutral or contradictory examples entailed and detected only 65/333 contradictions. Released DeBERTa accepted fewer unsupported pairs but rejected 259/334 supported ones. Keep it as a provisional diagnostic. The balanced lexical baseline is a serious comparator. None of these operating points establishes a reliable BMW publication gate. Single-seed public test results do not give BMW accuracy, issuer-level generalization or calibrated claim probabilities. [DeBERTa training history](https://huggingface.co/cross-encoder/nli-deberta-v3-small)

## Reproduce from a fresh checkout

```bash
git switch phase2/partial-checkpoints
git pull --ff-only
uv sync --frozen --group training --group ui --group ann
uv run --frozen --group training argus prepare-verifier
for task in climate anli; do
  uv run --frozen --group training python -m argus.public_bert prepare "$task"
  uv run --offline --frozen --group training python -m argus.public_bert train "$task" --run final-01
  uv run --offline --frozen --group training python -m argus.public_bert evaluate "$task" --run final-01
done
uv run --offline --frozen --group training --group ui --group ann pytest -q
```

The preparation stage can use `--offline` once the publisher files and BERT revision are cached. Raw datasets, local weights and investigation traces live under ignored `artifacts/`. Existing local runs can be inspected through `fit.json` and `test.json`. To inspect a tagged passage or compare NLI judgments on the same saved draft, use the fitted run directories.

```bash
uv run --offline --frozen argus evidence --db artifacts/bmw-development/corpus.sqlite3 \
  --id f90e57f80e0d2369985f3809079fdc308974563631de671bd07b0e987e40de91 \
  --climate-span 0 250 --climate-run artifacts/labeled/climate/final-01
uv run --offline --frozen argus check-draft --trace "$TRACE" --bert-run artifacts/labeled/anli/final-01
uv run --offline --frozen argus check-draft --trace "$TRACE"
```

Set `TRACE` to an accepted local investigation trace. Each assessment covers the actual cited span and records the model identity.

## Next decisions in order

1. Evaluate supported, unsupported and conflicting claims on finance or procurement evidence. FinNLI’s expert-annotated test partition is a candidate external transfer evaluation. Preserve it for evaluation only and distinguish its generated hypotheses from its expert references. Record errors involving owner, effective date, quantity and modality. Use fresh development data for any later tuning.
2. Compare the current agent with an agent-controlled follow-up limited to a source it has already found. Measure operative-clause recall, faithful attribution of every party, complete citations, abstentions, latency and budget exhaustion. The published trace audit gives a baseline for distinguishing retrieval failures from final-answer failures. No issuer- or question-specific routing is needed.
3. Before claiming exam completion, evaluate frozen BMW questions with independently verified answers and relevant evidence, including evidence-removal controls. Section 5 requires at least 50 distinct test queries. Published training labels remove the training annotation workload. The final project query evaluation measures a different outcome. Still open are upload-through-UI, end-to-end incremental graph updates, independent relation/verification metrics and the remaining resource comparisons.

Follow-up: [matched evidence-use replay](../phase4-evidence-use-replay.md) isolates the answer completeness failure before any source-scoped retrieval change. No new training labels or live policy change.

Evidence-only replay did not resolve role comprehension. [Source-scoped follow-up](../phase4-source-followup.md) now implements the separate navigation experiment as an opt-in tool. Published-label classifier decisions unchanged.

Source-followup evaluation showed no benefit. FinNLI expert test download could not be verified; [CLIMATE-FEVER transfer](../phase4-climate-transfer.md) is a distinct sustainability diagnostic, not a financial substitute or BMW benchmark.
