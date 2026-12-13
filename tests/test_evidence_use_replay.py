import json

import pytest

from argus.claim_ledger import digest
from argus.evidence_use_replay import packet_from_trace, assess_report, packet_message
from argus.retrieval_eval import DevelopmentCheck
from test_claim_ledger import make_draft


def setup(tmp_path):
    reader, draft, _ = make_draft(tmp_path)
    trace = next(tmp_path.glob("investigation-*.jsonl"))
    events = [json.loads(line) for line in trace.read_text().splitlines()]
    check = DevelopmentCheck.model_validate({"case_id": "test", "question": "What?",
        "required": [[{"document": "source", "terms": ["Graphite"]}]]})
    events[0]["question"] = check.question
    return reader, draft, events, check


def test_replay_packet_uses_observed_evidence_not_reference_answers(tmp_path):
    reader, draft, events, check = setup(tmp_path)
    packet, audit = packet_from_trace(events, check, reader)
    assert packet["evidence"]["E1"]["text"] == "Graphite."
    assert "required" not in packet_message(packet)
    assert "Australia" not in packet_message(packet)
    fingerprint = digest(packet)
    events[-1].update(report=None, reason="model_budget")
    same, audit = packet_from_trace(events, check, reader)
    assert digest(same) == fingerprint
    assert audit["cited_coverage"] == 0 and audit["retrieved_coverage"] == 1


def test_replay_checks_provenance_but_never_certifies_claims(tmp_path):
    reader, draft, events, check = setup(tmp_path)
    packet, _ = packet_from_trace(events, check, reader)
    # The historical fixture includes an unsupported Australia qualifier.
    # Reconstruct the exact replay citation, not unrelated retrieval scores.
    report = {**draft["report"], "citations": packet["evidence"]}
    result = assess_report(report, packet, check, reader)
    assert result["semantic_review"] == "pending"
    assert result["cited_group_matches"] == [True]
    assert assess_report(None, packet, check, reader)["semantic_review"] == "not_submitted"
    tampered = {**report, "citations": {"E1": {**packet["evidence"]["E1"], "text": "Changed."}}}
    with pytest.raises(ValueError, match="differs"):
        assess_report(tampered, packet, check, reader)
