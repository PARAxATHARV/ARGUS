from copy import deepcopy

import pytest

from argus.packet_diagnostics import production_packet, minimal_packet
from test_claim_ledger import make_draft


def test_production_packet_uses_returned_not_candidates(tmp_path):
    reader, draft, _ = make_draft(tmp_path)
    citation = draft["report"]["citations"]["E1"]
    hit = {k: citation[k] for k in ("document_id", "evidence_id", "span_start", "span_end")}
    output = {"events": [{"event":"search", "hits":[{**hit,"reference":"E1"}],
                          "diagnostics":{"candidate_spans":[{"evidence_id":"not-returned"}]}},
                         {"event":"read","reference":"E1","evidence_id":hit["evidence_id"],
                          "start":0,"end":len(citation["text"])}]}
    packet = production_packet(output, reader, 1, None)
    assert len(packet) == 1 and packet[0]["text"] == citation["text"]


def test_reviewed_minimal_packet_rejects_missing_or_redundant_spans(tmp_path):
    reader, draft, _ = make_draft(tmp_path)
    citation = draft["report"]["citations"]["E1"]
    gold = {"claims":[{"evidence_sets":[[citation]]}], "diagnostic_packet":[citation]}
    assert minimal_packet(gold, reader, 1, None) == [citation]
    gold["diagnostic_packet"] = []
    with pytest.raises(ValueError, match="required"):
        minimal_packet(gold, reader, 1, None)
    gold["diagnostic_packet"] = [citation, deepcopy(citation)]
    with pytest.raises(ValueError, match="Duplicate"):
        minimal_packet(gold, reader, 1, None)
