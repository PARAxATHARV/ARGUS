"""Evaluation-only transfer of frozen NLI classifiers to publisher CLIMATE-FEVER evidence labels."""
import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

from argus.nli_train import lexical_features
from argus.public_bert import PublicClassifier
from argus.public_data import load_split, sha, write_json, normalized
from argus.verifier import DebertaNLI, LABELS, MODEL_ID, MODEL_REVISION

PUBLISHER = "https://www.sustainablefinance.uzh.ch/en/research/climate-fever.html"
LABEL_MAP = {"SUPPORTS": "entailment", "REFUTES": "contradiction", "NOT_ENOUGH_INFO": "neutral"}
NAMES = list(LABELS.values())
ABSTAIN = "unassessed"


def load_pairs(path, *, full=True):
    rows, claims = [], set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        claim = json.loads(line)
        claim_id = claim["claim_id"]
        if not isinstance(claim_id, str) or claim_id in claims or not claim["claim"].strip():
            raise ValueError("Invalid or duplicate claim")
        claims.add(claim_id)
        if len(claim["evidences"]) != 5:
            raise ValueError("Expected five publisher evidence records per claim")
        for index, evidence in enumerate(claim["evidences"]):
            label = evidence["evidence_label"]
            if label not in LABEL_MAP or not evidence["evidence"].strip():
                raise ValueError("Unexpected publisher evidence or micro-verdict")
            votes = [v for v in evidence["votes"] if v is not None]
            rows.append({"id": f"{claim_id}:{index}", "claim_id": claim_id,
                         "evidence_id": evidence["evidence_id"], "article": evidence["article"],
                         "premise": evidence["evidence"], "hypothesis": claim["claim"],
                         "label": LABEL_MAP[label],
                         "unanimous": len(votes) >= 2 and all(v == label for v in votes)})
    if full and (len(claims) != 1535 or len(rows) != 7675 or set(r["label"] for r in rows) != set(NAMES)):
        raise ValueError("Input must be the full original CLIMATE-FEVER release (1535 claims, 7675 pairs)")
    return rows


def metrics(rows, predictions):
    gold = [r["label"] for r in rows]
    if len(predictions) != len(gold) or not set(predictions) <= set(NAMES + [ABSTAIN]):
        raise ValueError("Unexpected prediction labels or count")
    supported = sum(g == "entailment" for g in gold)
    unsupported = len(gold) - supported
    return {"count": len(rows),
            "classification": classification_report(gold, predictions, labels=NAMES,
                                                      output_dict=True, zero_division=0),
            "accuracy_all": sum(g == p for g, p in zip(gold, predictions)) / len(gold),
            "confusion_matrix": confusion_matrix(gold, predictions, labels=NAMES + [ABSTAIN]).tolist(),
            "label_order": NAMES + [ABSTAIN],
            "unassessed": predictions.count(ABSTAIN),
            "unsupported_acceptance_rate": sum(g != "entailment" and p == "entailment"
                                               for g, p in zip(gold, predictions)) / unsupported if unsupported else None,
            "false_rejection_rate": sum(g == "entailment" and p != "entailment"
                                         for g, p in zip(gold, predictions)) / supported if supported else None}


def predictions_for(judge, rows, batch_size):
    import torch

    tokenizer, model = judge.tokenizer, judge.model
    limit = min(512, tokenizer.model_max_length, model.config.max_position_embeddings)
    if set(model.config.id2label.values()) != set(NAMES):
        raise ValueError("Unexpected model label mapping")
    model.eval()
    output = []
    with torch.inference_mode():
        for offset in range(0, len(rows), batch_size):
            batch = rows[offset:offset + batch_size]
            inputs = tokenizer([r["premise"] for r in batch], [r["hypothesis"] for r in batch],
                               truncation=False, verbose=False)
            eligible = [i for i, ids in enumerate(inputs["input_ids"]) if len(ids) <= limit]
            labels = [ABSTAIN] * len(batch)
            if eligible:
                encoded = tokenizer.pad([{key: values[i] for key, values in inputs.items()}
                                         for i in eligible], padding=True, return_tensors="pt")
                predicted = model(**encoded).logits.argmax(dim=-1).tolist()
                for i, label in zip(eligible, predicted, strict=True):
                    labels[i] = model.config.id2label[label]
            output.extend(labels)
    return output


def evaluate(rows, *, anli_data, bert_run, cache, batch_size):
    start = perf_counter()
    manifest = anli_data / "manifest.json"
    spec = json.loads(manifest.read_text())
    if spec["task"] != "anli":
        raise ValueError("Expected the frozen ANLI training split")
    train = load_split(anli_data, spec, "train")
    bert = PublicClassifier(bert_run, "anli")
    if bert.record["manifest_sha256"] != sha(manifest):
        raise ValueError("BERT and lexical baselines must share the frozen ANLI training manifest")
    bert_provenance = bert.provenance
    # Fit only the ANLI lexical baseline. External labels never enter model fitting.
    vectorizer = TfidfVectorizer(ngram_range=(1, 2))
    features = vectorizer.fit_transform([lexical_features(r) for r in train])
    heldout = vectorizer.transform([lexical_features(r) for r in rows])
    gold = [r["label"] for r in train]
    predictions = {"majority_anli": [Counter(gold).most_common(1)[0][0]] * len(rows)}
    timings = {}
    for name, weight in (("tfidf_lr", None), ("tfidf_lr_balanced", "balanced")):
        t = perf_counter()
        classifier = LogisticRegression(random_state=42, max_iter=1000, class_weight=weight)
        classifier.fit(features, gold)
        predictions[name] = classifier.predict(heldout).tolist()
        timings[name] = perf_counter() - t
    t = perf_counter()
    predictions["bert_anli"] = predictions_for(bert, rows, batch_size)
    timings["bert_anli"] = perf_counter() - t
    del bert
    t = perf_counter()
    judge = DebertaNLI(cache)
    predictions["pretrained_deberta"] = predictions_for(judge, rows, batch_size)
    timings["pretrained_deberta"] = perf_counter() - t
    # Report all released labels and the more conservative unanimous-vote subset.
    agreed = [i for i, r in enumerate(rows) if r["unanimous"]]
    normalized_train = {normalized(r["premise"]) for r in train}
    overlaps = sum(normalized(r["premise"]) in normalized_train for r in rows)
    return {"status": "external_transfer_diagnostic_not_publication_gate",
            "publisher": PUBLISHER, "pair_count": len(rows),
            "claim_count": len({r["claim_id"] for r in rows}),
            "label_counts": dict(Counter(r["label"] for r in rows)),
            "unanimous_count": len(agreed),
            "exact_normalized_anli_training_premise_overlaps": overlaps,
            "anli_manifest_sha256": sha(manifest),
            "anli_train_sha256": spec["splits"]["train"]["sha256"],
            "bert": bert_provenance, "deberta": {"model": MODEL_ID, "revision": MODEL_REVISION},
            "results": {k: metrics(rows, v) for k, v in predictions.items()},
            "unanimous_subset_results": {k: metrics([rows[i] for i in agreed], [v[i] for i in agreed])
                                         for k, v in predictions.items()} if agreed else {},
            "timings_seconds": timings, "elapsed_seconds": perf_counter() - start,
            "pairs": [{**r, "predictions": {k: v[i] for k, v in predictions.items()}}
                      for i, r in enumerate(rows)],
            "limitations": [
                "Climate claim verification on Wikipedia, not financial or BMW supply-chain accuracy.",
                "Publisher sentence-level labels used unchanged; claim-level disputed labels are not NLI labels.",
                "Five pairs per claim are correlated; pair metrics are descriptive.",
                "Premise text alone, without article title or additional evidence, can omit context.",
                "Overlength inputs are unassessed, not silently truncated; counted as noncorrect.",
                "Exact normalized ANLI overlap check is not a full pretraining contamination audit.",
                "No threshold fitting, model selection, production approval or new human labels."
            ]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--anli-data", type=Path, default=Path("artifacts/labeled/anli/data"))
    parser.add_argument("--bert-run", type=Path, default=Path("artifacts/labeled/anli/final-01"))
    parser.add_argument("--cache", type=Path, default=Path("artifacts/models"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.output.exists() or not 1 <= args.batch_size <= 64:
        raise ValueError("Choose a fresh output and batch size 1–64")
    import torch
    torch.set_num_threads(4)
    rows = load_pairs(args.dataset)
    dataset_sha = sha(args.dataset)
    report = evaluate(rows, anli_data=args.anli_data, bert_run=args.bert_run,
                      cache=args.cache, batch_size=args.batch_size)
    report["dataset_sha256"] = dataset_sha
    report["batch_size"] = args.batch_size
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, report)
    print(json.dumps({k: v for k, v in report.items() if k != "pairs"}, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
