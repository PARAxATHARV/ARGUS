import json

import pytest
from transformers import BertConfig, BertForSequenceClassification, BertTokenizer

from argus import public_bert
from argus.public_data import clean_splits, sha, write_json


def test_split_hygiene_holds_out_shared_premises_even_for_other_hypotheses():
    passage = " ".join(f"w{i}" for i in range(50))

    def row(uid, premise, claim):
        return {"id": uid, "premise": premise, "hypothesis": claim}

    splits = {"test": [row("aa", passage, "first")],
              "dev": [row("ab", passage.upper(), "second"), row("ac", "different premise", "third")],
              "train": [row("ad", passage + " extra", "fourth"), row("ae", "different premise", "fifth"),
                        row("af", "training only", "last"), row("ag", "training only", "last")]}
    clean, excluded = clean_splits(splits)
    assert {s: [r["id"] for r in rows] for s, rows in clean.items()} == {
        "train": ["af"], "dev": ["ac"], "test": ["aa"]}
    assert excluded["train"] == {"near_premise": 1, "shared_premise": 1, "duplicate_pair": 1}


def test_training_selects_validation_epoch_without_opening_test(tmp_path, monkeypatch):
    base = tmp_path / "base"
    base.mkdir()
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "fossil", "energy", "office", "table"]
    (base / "vocab.txt").write_text("\n".join(vocab) + "\n")
    BertTokenizer(vocab=str(base / "vocab.txt")).save_pretrained(base)
    model = BertForSequenceClassification(BertConfig(vocab_size=len(vocab), hidden_size=8, num_hidden_layers=1,
                                                    num_attention_heads=2, intermediate_size=16))
    model.save_pretrained(base)
    monkeypatch.setattr(public_bert, "bert_files", lambda cache: str(base))
    data = tmp_path / "data"
    data.mkdir()
    splits = {}
    for split in ("train", "dev", "test"):
        rows = [{"id": split + str(i), "premise": t, "label": label} for i, (t, label) in enumerate(
            [("fossil energy", "climate_related"), ("office table", "other")])]
        path = data / f"{split}.jsonl"
        path.write_text("\n".join(json.dumps(r) for r in rows))
        splits[split] = {"sha256": sha(path)}
    write_json(data / "manifest.json", {"task": "climate", "splits": splits})
    heldout = data / "test.jsonl"
    heldout.rename(data / "sealed")
    real_evaluation = public_bert.evaluate_model
    results = iter([.8, .2])
    monkeypatch.setattr(public_bert, "evaluate_model", lambda *args: {
        "classification": {"macro avg": {"f1-score": next(results)}}})
    run = tmp_path / "run"
    fit = public_bert.train_model(data, run, base, 2, 2, .001)
    assert fit["selected_epoch"] == 1
    assert fit["encoder_before"] != fit["encoder_selected"]
    restored = public_bert.PublicClassifier(run, "climate")
    assert public_bert.parameter_digest(restored.model.bert.encoder.layer[0].attention.self.query.weight) == fit["encoder_selected"]
    with pytest.raises(ValueError, match="Wrong task"):
        public_bert.PublicClassifier(run, "anli")
    monkeypatch.setattr(public_bert, "evaluate_model", real_evaluation)
    heldout.write_text("changed")
    with pytest.raises(ValueError, match="fingerprint"):
        public_bert.test_model(data, run, base)
    heldout.write_bytes((data / "sealed").read_bytes())
    report = public_bert.test_model(data, run, base)
    assert report["results"]["bert"]["count"] == 2
    with pytest.raises(ValueError, match="already has"):
        public_bert.test_model(data, run, base)
