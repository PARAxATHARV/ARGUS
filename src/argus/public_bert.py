"""Fit, validate and evaluate compact BERT on frozen publisher-labeled splits."""
import argparse
import json
import random
import tempfile
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, classification_report, confusion_matrix, log_loss
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from argus.nli_train import evaluate, lexical_features, metrics as nli_metrics, parameter_digest
from argus.public_data import (BERT, BERT_REV, SEED, TASK_LABELS, bert_files, load_split,
                               prepare, sha, write_json)
from argus.verifier import DebertaNLI, MODEL_ID, MODEL_REVISION


def score(task, rows, predictions, probabilities=None):
    labels = TASK_LABELS[task]
    gold = [r["label"] for r in rows]
    if task == "anli":
        report = nli_metrics(rows, predictions)
        report.pop("predictions")
    else:
        report = {"count": len(rows), "label_order": labels,
                  "classification": classification_report(gold, predictions, labels=labels,
                                                          output_dict=True, zero_division=0),
                  "confusion_matrix": confusion_matrix(gold, predictions, labels=labels).tolist()}
    if probabilities is not None:
        ids = [labels.index(y) for y in gold]
        report["log_loss"] = float(log_loss(ids, probabilities, labels=list(range(len(labels)))))
        if task == "climate":
            report["climate_average_precision"] = float(average_precision_score(ids, probabilities[:, 1]))
    return report


def baseline_predictions(task, train, rows):
    labels = TASK_LABELS[task]
    convert = lexical_features if task == "anli" else lambda r: r["premise"]
    gold = [r["label"] for r in train]
    majority = Counter(gold).most_common(1)[0][0]
    reports = {"majority": score(task, rows, [majority] * len(rows))}
    vectorizer = TfidfVectorizer(ngram_range=(1, 2))
    features = vectorizer.fit_transform([convert(r) for r in train])
    heldout = vectorizer.transform([convert(r) for r in rows])
    for name, weight in (("tfidf_lr", None), ("tfidf_lr_balanced", "balanced")):
        classifier = LogisticRegression(random_state=SEED, max_iter=1000, class_weight=weight)
        classifier.fit(features, gold)
        probs = classifier.predict_proba(heldout)
        probs = probs[:, [list(classifier.classes_).index(label) for label in labels]]
        reports[name] = score(task, rows, [labels[i] for i in probs.argmax(axis=1)], probs)
    return reports


def pretrained_score(cache, rows, batch_size):
    judge = DebertaNLI(cache)
    result = evaluate(judge, rows, "cpu", batch_size)
    result.pop("predictions")
    return result


def encode(tokenizer, task, rows):
    pair = [r["hypothesis"] for r in rows] if task == "anli" else None
    tokens = tokenizer([r["premise"] for r in rows], pair, truncation=False, verbose=False)
    lengths = list(map(len, tokens["input_ids"]))
    if task == "anli" and max(lengths) > 512:
        raise ValueError("An NLI pair exceeds BERT's context limit")
    if max(lengths) > 512:
        tokens = tokenizer([r["premise"] for r in rows], max_length=512, truncation=True)
    return [dict(zip(tokens.keys(), v)) for v in zip(*tokens.values(), strict=True)], sum(n > 512 for n in lengths)


def batches(tokenizer, data, order, batch_size):
    for offset in range(0, len(order), batch_size):
        indexes = order[offset:offset + batch_size]
        batch = tokenizer.pad([data[i] for i in indexes], padding=True, return_tensors="pt")
        yield indexes, batch


def predictions(model, tokenizer, data, batch_size):
    model.eval()
    probabilities = []
    with torch.inference_mode():
        for _, batch in batches(tokenizer, data, list(range(len(data))), batch_size):
            probabilities.extend(model(**batch).logits.softmax(dim=-1).tolist())
    probs = np.asarray(probabilities)
    return probs / probs.sum(axis=1, keepdims=True)


def evaluate_model(task, model, tokenizer, rows, data, batch_size):
    probs = predictions(model, tokenizer, data, batch_size)
    return score(task, rows, [TASK_LABELS[task][i] for i in probs.argmax(axis=1)], probs)


def checkpoint_files(path):
    return {f.name: sha(f) for f in sorted(path.iterdir()) if f.is_file()}


def train_model(directory, run, cache, epochs, batch_size, lr):
    if run.exists():
        raise ValueError("Choose a new training run directory")
    run.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=run.parent) as tmp:
        staged = Path(tmp) / "run"
        staged.mkdir()
        result = fit_checkpoint(directory, staged, cache, epochs, batch_size, lr)
        staged.rename(run)
    return result


def fit_checkpoint(directory, run, cache, epochs, batch_size, lr):
    start = perf_counter()
    manifest = directory / "manifest.json"
    spec = json.loads(manifest.read_text())
    task = spec["task"]
    labels = TASK_LABELS[task]
    train, dev = (load_split(directory, spec, split) for split in ("train", "dev"))
    rng = random.Random(SEED)
    torch.manual_seed(SEED)
    base = bert_files(cache)
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        base, local_files_only=True, use_safetensors=True,
        id2label=dict(enumerate(labels)), label2id={name: i for i, name in enumerate(labels)})
    if model.config.model_type != "bert":
        raise ValueError("Expected a BERT encoder")
    train_data, train_clipped = encode(tokenizer, task, train)
    dev_data, dev_clipped = encode(tokenizer, task, dev)
    gold = torch.tensor([labels.index(r["label"]) for r in train])
    parameter = model.bert.encoder.layer[0].attention.self.query.weight
    before = parameter_digest(parameter)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.01)
    history = []
    best = -1.
    checkpoint = run / "checkpoint"
    for epoch in range(1, epochs + 1):
        order = list(range(len(train)))
        rng.shuffle(order)
        model.train()
        loss_sum = 0.
        steps = 0
        for indexes, batch in batches(tokenizer, train_data, order, batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = model(**batch, labels=gold[indexes]).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            loss_sum += loss.item() * len(indexes)
            steps += 1
        dev_metrics = evaluate_model(task, model, tokenizer, dev, dev_data, batch_size)
        macro = dev_metrics["classification"]["macro avg"]["f1-score"]
        history.append({"epoch": epoch, "train_loss": loss_sum / len(train), "steps": steps,
                        "validation": dev_metrics})
        print(json.dumps({"epoch": epoch, "validation_macro_f1": macro}), flush=True)
        if macro > best:
            best, chosen = macro, epoch
            after = parameter_digest(parameter)
            model.save_pretrained(checkpoint, safe_serialization=True)
            tokenizer.save_pretrained(checkpoint)
    if after == before:
        raise ValueError("Selected BERT encoder weights did not change")
    record = {"task": task, "model": BERT, "revision": BERT_REV, "seed": SEED, "device": "cpu",
              "torch": str(torch.__version__), "threads": torch.get_num_threads(),
              "epochs": epochs, "selected_epoch": chosen, "selection": "maximum validation macro F1, earliest tie",
              "batch_size": batch_size, "learning_rate": lr, "encoder_before": before, "encoder_selected": after,
              "label_order": labels, "manifest_sha256": sha(manifest), "checkpoint_files": checkpoint_files(checkpoint),
              "truncated": {"train": train_clipped, "dev": dev_clipped}, "history": history,
              "validation_baselines": baseline_predictions(task, train, dev), "elapsed_seconds": perf_counter() - start}
    if task == "anli":
        record["validation_baselines"]["pretrained_deberta"] = pretrained_score(cache, dev, batch_size)
    write_json(run / "fit.json", record)
    return record


class PublicClassifier:
    def __init__(self, run, task):
        self.record = json.loads((run / "fit.json").read_text())
        path = run / "checkpoint"
        if (self.record["task"] != task or checkpoint_files(path) != self.record["checkpoint_files"]):
            raise ValueError("Wrong task or modified classifier checkpoint")
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True,
                                                                      use_safetensors=True)
        if self.model.config.id2label != dict(enumerate(TASK_LABELS[task])):
            raise ValueError("Checkpoint label mapping differs from the declared task")
        self.model.eval()
        self.task = task

    @property
    def provenance(self):
        return {"model": self.record["model"], "revision": self.record["revision"], "task": self.task,
                "weights_sha256": self.record["checkpoint_files"]["model.safetensors"],
                "training_manifest_sha256": self.record["manifest_sha256"],
                "selected_epoch": self.record["selected_epoch"]}

    def predict(self, premise, hypothesis=None):
        if (self.task == "anli") != (hypothesis is not None):
            raise ValueError("Expected two texts for NLI and one paragraph for climate detection")
        inputs = self.tokenizer(premise, hypothesis, truncation=self.task == "climate", max_length=512
                                if self.task == "climate" else None, return_tensors="pt", verbose=False)
        if inputs["input_ids"].shape[1] > 512:
            return None
        with torch.inference_mode():
            return TASK_LABELS[self.task][int(self.model(**inputs).logits.argmax(dim=-1).item())]


def test_model(directory, run, cache):
    target = run / "test.json"
    if target.exists():
        raise ValueError("This frozen run already has a test report")
    manifest = directory / "manifest.json"
    spec = json.loads(manifest.read_text())
    task = spec["task"]
    classifier = PublicClassifier(run, task)
    record = classifier.record
    if sha(manifest) != record["manifest_sha256"]:
        raise ValueError("Test dataset differs from frozen training manifest")
    rows = load_split(directory, spec, "test")
    train = load_split(directory, spec, "train")
    data, clipped = encode(classifier.tokenizer, task, rows)
    results = baseline_predictions(task, train, rows)
    results["bert"] = evaluate_model(task, classifier.model, classifier.tokenizer, rows, data, record["batch_size"])
    if task == "anli":
        results["pretrained_deberta"] = pretrained_score(cache, rows, record["batch_size"])
    report = {"task": task, "fit_sha256": sha(run / "fit.json"), "manifest_sha256": sha(manifest),
              "test_sha256": spec["splits"]["test"]["sha256"], "test_truncated": clipped,
              "selected_epoch": record["selected_epoch"], "results": results}
    if task == "anli":
        report["incumbent"] = {"model": MODEL_ID, "revision": MODEL_REVISION}
    write_json(target, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "train", "evaluate"))
    parser.add_argument("task", choices=tuple(TASK_LABELS))
    parser.add_argument("--root", type=Path, default=Path("artifacts/labeled"))
    parser.add_argument("--run", default="bert-01")
    parser.add_argument("--cache", type=Path, default=Path("artifacts/models"))
    parser.add_argument("--archive", type=Path, default=Path("artifacts/nli/anli_v1.0.zip"))
    parser.add_argument("--offline", action="store_true", help="Prepare using cached inputs only")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    args = parser.parse_args()
    if not 1 <= args.epochs <= 20 or not 1 <= args.batch_size <= 64 or not 0 < args.learning_rate <= .01:
        parser.error("Invalid local training parameters")
    torch.set_num_threads(4)
    root = args.root / args.task
    data, run = root / "data", root / args.run
    if args.stage == "prepare":
        result = prepare(args.task, data, args.cache, args.archive, args.offline)
    elif args.stage == "train":
        result = train_model(data, run, args.cache, args.epochs, args.batch_size, args.learning_rate)
    else:
        result = test_model(data, run, args.cache)
    print(json.dumps({"task": args.task, "stage": args.stage, "directory": str(data if args.stage == "prepare" else run),
                      "selected_epoch": result.get("selected_epoch")}))


if __name__ == "__main__":
    main()
