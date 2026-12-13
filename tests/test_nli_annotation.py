import asyncio
import csv
from types import SimpleNamespace

import pytest

from argus.nli_annotation import FIELDS, collect_reviews, propose_training, write_packets


def rows():
    return [{"id": f"{s}-{i}", "split": s, "source_family": s, "premise": f"{s} premise",
             "hypothesis": "", "label": None, "author": "", "reviewer": "",
             "review_status": "pending", "review_note": ""}
            for s in ("train", "dev", "test") for i in range(3)]


def test_proposals_never_send_dev_test_or_approve():
    class Model:
        async def ainvoke(self, messages):
            assert "train premise" in messages[1][1]
            assert "dev premise" not in messages[1][1] and "test premise" not in messages[1][1]
            return SimpleNamespace(content='{"entailment":{"hypothesis":"A","note":"one"},'
                                   '"contradiction":{"hypothesis":"B","note":"two"},'
                                   '"neutral":{"hypothesis":"C","note":"three"}}')

    proposed, failures = asyncio.run(propose_training(rows(), Model(), "ai:fixture"))
    assert not failures
    assert sum(bool(r["hypothesis"]) for r in proposed) == 3
    assert all(r["review_status"] == "pending" and not r["reviewer"] for r in proposed)
    assert all(not r["hypothesis"] for r in proposed if r["split"] != "train")


def test_review_requires_explicit_human_decisions_and_original_premise(tmp_path):
    original = rows()
    write_packets(original, tmp_path)
    with pytest.raises(ValueError, match="Human review"):
        collect_reviews(original, tmp_path)

    for split in ("train", "dev", "test"):
        path = tmp_path / (split + ".csv")
        with path.open(encoding="utf-8-sig", newline="") as f:
            review = list(csv.DictReader(f))
        for row in review:
            row.update(hypothesis="A claim.", label="neutral", author="author",
                       reviewer="reviewer", review_status="approved", review_note="Checked premise.")
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(review)
    approved, excluded = collect_reviews(original, tmp_path)
    assert len(approved) == 9 and not excluded
    path = tmp_path / "test.csv"
    with path.open(encoding="utf-8-sig", newline="") as f:
        review = list(csv.DictReader(f))
    review[0]["author"] = "ai:fixture"
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(review)
    with pytest.raises(ValueError, match="human-authored"):
        collect_reviews(original, tmp_path)
