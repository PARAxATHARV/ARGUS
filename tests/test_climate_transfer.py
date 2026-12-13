import json

import pytest

from argus.climate_transfer import load_pairs, metrics


def test_publisher_micro_verdict_not_claim_label(tmp_path):
    record = {"claim_id": "0", "claim": "Claim.", "claim_label": "DISPUTED",
              "evidences": [
                  {"evidence_id": str(i), "article": "Article", "evidence": "Evidence.",
                   "evidence_label": label, "votes": [label, label, None]}
                  for i, label in enumerate(["SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO",
                                             "SUPPORTS", "REFUTES"])]}
    record["evidences"][2]["votes"] = ["SUPPORTS", "NOT_ENOUGH_INFO", None]
    path = tmp_path / "test.jsonl"
    path.write_text(json.dumps(record) + "\n")
    rows = load_pairs(path, full=False)
    assert [r["label"] for r in rows] == ["entailment", "contradiction", "neutral",
                                          "entailment", "contradiction"]
    assert rows[0]["unanimous"] and not rows[2]["unanimous"]
    with pytest.raises(ValueError, match="full original"):
        load_pairs(path)


def test_abstentions_stay_in_denominator():
    rows = [{"label": label} for label in ("entailment", "neutral", "contradiction")]
    result = metrics(rows, ["unassessed", "entailment", "contradiction"])
    assert result["count"] == 3 and result["unassessed"] == 1
    assert result["accuracy_all"] == 1 / 3
    assert result["unsupported_acceptance_rate"] == .5
    assert result["false_rejection_rate"] == 1
    assert sum(map(sum, result["confusion_matrix"])) == 3
