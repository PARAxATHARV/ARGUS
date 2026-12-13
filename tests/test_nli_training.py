import json
from pathlib import Path

import pytest

from argus.nli_dataset import load_dataset
from argus.nli_train import metrics, train_epoch, parameter_digest


def test_smoke_split_validation_and_leakage(tmp_path):
    path = Path("data/nli-fictional-smoke.jsonl")
    groups = load_dataset(path, smoke=True)
    assert {s: len(rows) for s, rows in groups.items()} == {"train": 12, "dev": 6, "test": 6}
    with pytest.raises(ValueError, match="review"):
        load_dataset(path)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[-1]["source_family"] = rows[0]["source_family"]
    target = tmp_path / "leak.jsonl"
    target.write_text("\n".join(json.dumps(r) for r in rows))
    with pytest.raises(ValueError, match="leakage"):
        load_dataset(target, smoke=True)


def test_metrics_distinguish_unsupported_acceptance_and_false_rejection():
    rows = [{"id": str(i), "label": label} for i, label in enumerate(["entailment", "neutral", "contradiction"])]
    result = metrics(rows, ["neutral", "entailment", "contradiction"])
    assert result["unsupported_acceptance_rate"] == .5
    assert result["false_rejection_rate"] == 1
    assert sum(map(sum, result["confusion_matrix"])) == 3


def test_training_epoch_really_updates_parameters():
    import random
    from types import SimpleNamespace
    import torch

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Linear(2, 3)

        def forward(self, input_ids, labels):
            logits = self.weight(input_ids.float())
            return SimpleNamespace(loss=torch.nn.functional.cross_entropy(logits, labels))

    class Tokenizer:
        def __call__(self, premises, hypotheses, **kwargs):
            return {"input_ids": torch.ones((len(premises), 2))}

    model = Tiny()
    judge = SimpleNamespace(model=model, tokenizer=Tokenizer())
    before = parameter_digest(model.weight.weight)
    rows = [{"premise": "fictional", "hypothesis": "claim", "label": "neutral"}] * 2
    result = train_epoch(judge, rows, torch.optim.AdamW(model.parameters(), lr=0.01), "cpu", 2, random.Random(42))
    assert result["steps"] == 1
    assert parameter_digest(model.weight.weight) != before
