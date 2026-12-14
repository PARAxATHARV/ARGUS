import pytest

from argus.claim_ledger import digest
from argus.development_review import apply_decisions, decision_template


def example():
    row = {"id": "fixture", "author": "ai:author", "review_status": "pending",
           "reviewer": "", "review_note": "", "gaps": ["Missing fact"]}
    return {"snapshot": 1, "cases": [{"case": row, "case_sha256": digest(row),
                                      "gap_export_sha256": "fixture-gap"}]}


def test_pending_review_cannot_be_finalized():
    packet = example()
    decisions = decision_template(packet)
    with pytest.raises(ValueError):
        apply_decisions(packet, decisions)
    decisions["reviewer"] = "Independent human"
    with pytest.raises(ValueError):
        apply_decisions(packet, decisions)


def test_gap_case_needs_documented_review_and_packet_identity():
    packet = example()
    decisions = decision_template(packet)
    decisions["reviewer"] = "Independent human"
    d = decisions["decisions"][0]
    d.update(decision="approved", review_note="Fixture reviewed")
    with pytest.raises(ValueError, match="gap review"):
        apply_decisions(packet, decisions)
    d["gap_review_note"] = "Fixture corpus checked"
    assert apply_decisions(packet, decisions)[0]["review_status"] == "approved"
    assert packet["cases"][0]["case"]["review_status"] == "pending"
    d["gap_export_sha256"] = "changed"
    with pytest.raises(ValueError):
        apply_decisions(packet, decisions)


def test_ai_cannot_approve_review():
    packet = example()
    decisions = decision_template(packet)
    decisions["reviewer"] = "ai:reviewer"
    with pytest.raises(ValueError, match="human"):
        apply_decisions(packet, decisions)
