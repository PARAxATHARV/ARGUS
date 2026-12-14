import pytest

from argus.relation_scope_pilot import Proposal, inspect


@pytest.mark.parametrize("subject,predicate,object_,quote", [
    ("Alpha", "invests_in", "Beta", "Alpha has taken a stake in Beta."),
    ("Alpha", "technology_partnership", "Beta", "Alpha partnered with Beta on catalyst technology."),
    ("Alpha", "technology_demonstrated_at", "Valley Mine", "Alpha has commercially proven its technology at Gamma’s Valley Mine."),
    ("Gamma", "site_association", "Valley Mine", "The technology is used at Gamma’s Valley Mine."),
])
def test_additional_predicates_require_exact_evidence(subject, predicate, object_, quote):
    w = {"excerpt": "Prefix. " + quote, "start_char": 7, "evidence_id": "fictional"}
    p = Proposal(subject=subject, predicate=predicate, object=object_, quote=quote)
    result = inspect(w, p)
    assert result["status"] == "candidate_pending_semantic_review"
    assert result["span_start"] == 15
    assert result["span_end"] - result["span_start"] == len(quote)
    assert inspect({**w, "excerpt": "Different text."}, p)["status"] == "rejected"


@pytest.mark.parametrize("quote", [
    "Alpha will invest in Beta.",
    "Alpha has not taken a stake in Beta.",
    "Alpha signed a supply agreement with Beta.",
    "Alpha. Another company has taken a stake in Beta.",
])
def test_investment_gate_does_not_conflate_supply_or_intent(quote):
    p = Proposal(subject="Alpha", predicate="invests_in", object="Beta", quote=quote)
    assert inspect({"excerpt": quote, "start_char": 0, "evidence_id": "fictional"}, p)["status"] == "rejected"
