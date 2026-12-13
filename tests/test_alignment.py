import asyncio
from types import SimpleNamespace

import pytest

from argus.alignment import AXES, Alignment, classify_alignment, selected_pairs, assess_pairs
from argus.context_verification import compare_context
from argus.claim_ledger import digest
from test_claim_ledger import make_draft

CLAIM = "Mine A produced 8 tonnes in 2024."
PREMISE = "Mine A produced 5 tonnes in 2024."


def assessment(**updates):
    same = {"relation": "same", "claim_quote": "Mine A", "evidence_quote": "Mine A"}
    na = {"relation": "not_applicable", "claim_quote": "", "evidence_quote": ""}
    fields = {name: na.copy() for name in AXES}
    fields.update(entity=same.copy(),
                  proposition={"relation": "same", "claim_quote": "produced", "evidence_quote": "produced"},
                  period={"relation": "same", "claim_quote": "2024", "evidence_quote": "2024"},
                  unit={"relation": "same", "claim_quote": "tonnes", "evidence_quote": "tonnes"})
    fields.update(updates)
    return Alignment.model_validate(fields)


def test_alignment_routes_conflict_and_incomparable_context():
    assert classify_alignment(assessment(), CLAIM, PREMISE, "contradiction", "contradiction")["status"] == "aligned_conflict_candidate"
    different = assessment(period={"relation": "different", "claim_quote": "2024", "evidence_quote": "2025"})
    assert classify_alignment(different, CLAIM, PREMISE.replace("2024", "2025"),
                              "contradiction", "contradiction")["status"] == "different_context_candidate"
    assert classify_alignment(different, CLAIM, PREMISE, "contradiction", "contradiction")["status"] == "invalid_alignment_quotes"
    unknown = assessment(entity={"relation": "unknown", "claim_quote": "", "evidence_quote": ""})
    assert classify_alignment(unknown, CLAIM, PREMISE, "contradiction", "contradiction")["status"] == "unresolved_alignment"
    assert classify_alignment(assessment(), CLAIM, PREMISE, "contradiction", "neutral")["status"] == "unstable_or_unassessed_nli"
    assert classify_alignment(assessment(), CLAIM, PREMISE, "neutral", "entailment")["publication_status"] == "withheld_pending_verified_gate"


def test_alignment_reconstructs_pairs_and_rejects_modified_trace(tmp_path):
    reader, draft, sha = make_draft(tmp_path)

    class Judge:
        def predict(self, premise, hypothesis):
            return "entailment" if "Source title" in premise else "neutral"

    comparison = compare_context(draft, reader, Judge(), trace_sha256=sha, verifier={"model": "fixture"})
    pairs = selected_pairs(comparison, draft, sha, reader)
    assert len(pairs) == 2
    assert all(p["origin"] == "cited" for p in pairs)
    with pytest.raises(ValueError, match="Trace checksum"):
        selected_pairs(comparison, draft, "0" * 64, reader)
    comparison["claims"][0]["claim"] = "changed"
    with pytest.raises(ValueError, match="checksum"):
        selected_pairs(comparison, draft, sha, reader)
    comparison["comparison_sha256"] = digest({k: v for k, v in comparison.items() if k != "comparison_sha256"})
    with pytest.raises(ValueError, match="Claim text"):
        selected_pairs(comparison, draft, sha, reader)


def test_alignment_budget_and_malformed_output():
    class Model:
        async def ainvoke(self, messages):
            return SimpleNamespace(content="invalid JSON")

    pairs = [{"claim": CLAIM, "premise": PREMISE, "passage_only": "contradiction",
              "contextual": "contradiction"}] * 2
    records = asyncio.run(assess_pairs(pairs, Model(), max_pairs=1))
    assert len(records) == 1
    assert records[0]["status"] == "alignment_failed"
    assert records[0]["publication_status"] == "withheld_pending_verified_gate"
