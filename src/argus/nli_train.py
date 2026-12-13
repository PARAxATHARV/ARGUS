"""Actual local DeBERTa NLI fine-tuning; no deployment or publication."""
import argparse
import hashlib
import json
import random
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import make_pipeline

from argus.corpus import Corpus
from argus.nli_dataset import load_dataset, SPLITS
from argus.verifier import DebertaNLI, LABELS, MODEL_ID, MODEL_REVISION

NAMES = [LABELS[i] for i in range(3)]
IDS = {name: index for index, name in LABELS.items()}


def metrics(rows, predictions):
    gold = [r["label"] for r in rows]
    if len(gold) != len(predictions):
        raise ValueError("Prediction count mismatch")
    if any(p not in NAMES for p in predictions):
        raise ValueError("Unassessed or unknown prediction")
    unsupported = sum(g != "entailment" for g in gold)
    supported = sum(g == "entailment" for g in gold)
    false_accept = sum(g != "entailment" and p == "entailment" for g, p in zip(gold, predictions))
    false_reject = sum(g == "entailment" and p != "entailment" for g, p in zip(gold, predictions))
    return {"count": len(rows),
            "classification": classification_report(gold, predictions, labels=NAMES, output_dict=True, zero_division=0),
            "confusion_matrix": confusion_matrix(gold, predictions, labels=NAMES).tolist(),
            "label_order": NAMES, "unsupported_acceptance_rate": false_accept / unsupported if unsupported else None,
            "false_rejection_rate": false_reject / supported if supported else None,
            "predictions": [{"id": r["id"], "reference": g, "prediction": p}
                            for r, g, p in zip(rows, gold, predictions, strict=True)]}


def lexical_features(row):
    # Mark the two roles so identical words in premise/hypothesis are distinguishable.
    import re
    return " ".join(prefix + word for prefix, field in (("p_", "premise"), ("h_", "hypothesis"))
                    for word in re.findall(r"\w+", row[field].casefold()))


def check_lengths(judge, groups):
    for rows in groups.values():
        for row in rows:
            tokens = judge.tokenizer(row["premise"], row["hypothesis"], truncation=False,
                                     verbose=False)["input_ids"]
            if len(tokens) > judge.max_tokens:
                raise ValueError(f"Input too long: {row['id']} ({len(tokens)} tokens); revise annotation without truncation")


def batch_inputs(judge, rows, device):
    encoded = judge.tokenizer([r["premise"] for r in rows], [r["hypothesis"] for r in rows],
                              padding=True, truncation=False, return_tensors="pt")
    return {k: v.to(device) for k, v in encoded.items()}


def evaluate(judge, rows, device, batch_size):
    import torch

    judge.model.eval()
    labels = []
    with torch.inference_mode():
        for offset in range(0, len(rows), batch_size):
            inputs = batch_inputs(judge, rows[offset:offset + batch_size], device)
            labels.extend(LABELS[i] for i in judge.model(**inputs).logits.argmax(dim=-1).tolist())
    return metrics(rows, labels)


def train_epoch(judge, rows, optimizer, device, batch_size, rng):
    import torch

    order = list(rows)
    rng.shuffle(order)
    judge.model.train()
    losses = []
    for offset in range(0, len(order), batch_size):
        batch = order[offset:offset + batch_size]
        inputs = batch_inputs(judge, batch, device)
        labels = torch.tensor([IDS[r["label"]] for r in batch], dtype=torch.long, device=device)
        optimizer.zero_grad(set_to_none=True)
        loss = judge.model(**inputs, labels=labels).loss
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(judge.model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return {"steps": len(losses), "mean_batch_loss": float(np.mean(losses)), "batch_losses": losses}


def parameter_digest(parameter):
    return hashlib.sha256(parameter.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def experiment(groups, cache, output, *, epochs, batch_size, learning_rate, seed, device, smoke, threads=4):
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    if device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS unavailable; use CPU explicitly")
    start = perf_counter()
    judge = DebertaNLI(cache)
    check_lengths(judge, {s: groups[s] for s in ("train", "dev")})
    judge.model.to(device)
    train = groups["train"]
    lexical = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), LogisticRegression(max_iter=1000, random_state=seed))
    lexical.fit([lexical_features(r) for r in train], [r["label"] for r in train])
    pretrained = {"dev": evaluate(judge, groups["dev"], device, batch_size)}
    # Full task-specific fine-tuning, not inference or a frozen-head probe.
    trainable = [(name, p) for name, p in judge.model.named_parameters() if p.requires_grad]
    encoder_name, encoder_parameter = next((name, p) for name, p in trainable if "encoder.layer" in name and p.ndim >= 2)
    before = parameter_digest(encoder_parameter)
    optimizer = torch.optim.AdamW((p for _, p in trainable), lr=learning_rate, weight_decay=0.01)
    rng = random.Random(seed)
    history = []
    checkpoint = output / "checkpoint"
    best_f1 = -1.
    for epoch in range(epochs):
        epoch_start = perf_counter()
        row = train_epoch(judge, train, optimizer, device, batch_size, rng)
        row.update(epoch=epoch + 1, elapsed_seconds=perf_counter() - epoch_start,
                   dev=evaluate(judge, groups["dev"], device, batch_size))
        history.append(row)
        dev_f1 = row["dev"]["classification"]["macro avg"]["f1-score"]
        if dev_f1 > best_f1:
            best_f1, selected_epoch = dev_f1, epoch + 1
            after = parameter_digest(encoder_parameter)
            judge.model.save_pretrained(checkpoint, safe_serialization=True)
            judge.tokenizer.save_pretrained(checkpoint)
        print(json.dumps({"epoch": row["epoch"], "steps": row["steps"], "loss": row["mean_batch_loss"],
                          "dev_macro_f1": row["dev"]["classification"]["macro avg"]["f1-score"]}), flush=True)
    if before == after:
        raise ValueError("Tracked encoder tensor did not change; fine-tuning not demonstrated")
    n_trainable = sum(p.numel() for _, p in trainable)
    del optimizer, trainable, encoder_parameter
    check_lengths(judge, {"test": groups["test"]})
    judge.model = type(judge.model).from_pretrained(checkpoint, local_files_only=True,
                                                   use_safetensors=True).to(device)
    tuned = {"dev": history[selected_epoch - 1]["dev"], "test": evaluate(judge, groups["test"], device, batch_size)}
    del judge
    incumbent = DebertaNLI(cache)
    incumbent.model.to(device)
    pretrained["test"] = evaluate(incumbent, groups["test"], device, batch_size)
    baseline = {s: metrics(groups[s], lexical.predict([lexical_features(r) for r in groups[s]]).tolist())
                for s in ("dev", "test")}
    return {"status": "fictional_training_smoke_only" if smoke else "reviewed_domain_experiment",
            "model": MODEL_ID, "revision": MODEL_REVISION, "device": device,
            "torch_version": torch.__version__, "seed": seed, "threads": threads, "epochs": epochs,
            "batch_size": batch_size, "learning_rate": learning_rate,
            "trainable_parameters": n_trainable, "selected_epoch": selected_epoch,
            "encoder_tensor": encoder_name, "encoder_before_sha256": before, "encoder_after_sha256": after,
            "encoder_weights_changed": True, "optimizer_steps": sum(h["steps"] for h in history),
            "split_counts": {s: len(groups[s]) for s in SPLITS},
            "source_families": {s: sorted({r["source_family"] for r in groups[s]}) for s in SPLITS},
            "lexical_baseline": baseline, "pretrained_nli": pretrained, "fine_tuned_nli": tuned,
            "training_history": history, "elapsed_seconds": perf_counter() - start,
            "checkpoint": str(checkpoint),
            "limitations": ["Smoke fixtures are fictional and cannot establish domain improvement.",
                            "Reviewed domain split excludes supervised source families, not all prior project exposure.",
                            "Epoch selected by validation macro F1 with earliest tie. Scores are uncalibrated.",
                            "Review metadata is a declared review record, not authentication.",
                            "No production verifier or publication policy changed."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--db", type=Path, default=Path("artifacts/bmw-development/corpus.sqlite3"))
    parser.add_argument("--model-cache", type=Path, default=Path("artifacts/models"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.epochs <= 10 or not 1 <= args.batch_size <= 8 or not 0 < args.learning_rate <= 0.001 or not 1 <= args.threads <= 8:
        raise ValueError("Training settings outside local pilot bounds")
    if args.output.exists():
        raise ValueError("Choose a new training output directory")
    groups = load_dataset(args.dataset, smoke=args.smoke,
                          corpus=None if args.smoke else Corpus(args.db, read_only=True))
    args.output.mkdir(parents=True, exist_ok=False)
    report = experiment(groups, args.model_cache, args.output, epochs=args.epochs,
                        batch_size=args.batch_size, learning_rate=args.learning_rate, seed=args.seed,
                        device=args.device, smoke=args.smoke, threads=args.threads)
    report["dataset_sha256"] = hashlib.sha256(args.dataset.read_bytes()).hexdigest()
    with (args.output / "results.json").open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")
    print(json.dumps({k: v for k, v in report.items()
                      if k not in {"lexical_baseline", "pretrained_nli", "fine_tuned_nli", "training_history"}} |
                     {"test_macro_f1": {k: report[k]["test"]["classification"]["macro avg"]["f1-score"]
                                       for k in ("lexical_baseline", "pretrained_nli", "fine_tuned_nli")}}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
