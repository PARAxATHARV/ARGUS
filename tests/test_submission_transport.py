import asyncio
import json

import pytest

from argus.investigator import DraftInput, InvestigationRun, decode_report_arrays
from test_claim_ledger import make_draft


def test_transport_decodes_only_one_layer_and_preserves_every_entry():
    original = {"findings": [{"claim": "A claim.", "references": ["E1"]}], "gaps": []}
    wire = {"findings": json.dumps(original["findings"]), "gaps": "[]"}
    draft, fields = decode_report_arrays(wire)
    assert draft == DraftInput.model_validate(original)
    assert fields == ["findings", "gaps"]
    assert decode_report_arrays(original) is None
    assert decode_report_arrays({**wire, "findings": json.dumps(wire["findings"])}) is None
    assert decode_report_arrays({**wire, "extra": True}) is None


@pytest.mark.parametrize("bad", [
    '[{"claim":"A","claim":"B","references":["E1"]}]',
    '[{"claim":"A","references":["E1"],"extra":1}]',
    '[{"claim":"A","references":[]}]',
    '[{"claim":"A","references":["E1"]},{"claim":"B","references":[]}]',
    '[{"claim":"A","references":"E1"}]',
    '{"claim":"A","references":["E1"]}',
    '["A"]',
    '[NaN]',
    ' ' * 33000 + '[]',
])
def test_transport_does_not_repair_malformed_content(bad):
    assert decode_report_arrays({"findings": bad, "gaps": []}) is None


def test_decoded_report_uses_original_reference_gate(tmp_path):
    reader, _, _ = make_draft(tmp_path)
    run = InvestigationRun(reader, 1)
    asyncio.run(run.search("bm25", "graphite", 2))
    unseen = {"findings": '[{"claim":"An unsupported claim.","references":["E999"]}]', "gaps": []}
    assert run.accept_serialized_submission(unseen)["status"] == "rejected"
    assert run.report is None
    wire = {"findings": '[{"claim":"The release mentions graphite.","references":["E1"]}]', "gaps": "[]"}
    assert run.accept_serialized_submission(wire)["status"] == "accepted_as_unverified_draft"
    assert run.report["status"] == "unverified_draft"
    assert run.report["findings"] == [{"claim": "The release mentions graphite.", "references": ["E1"]}]
    assert sum(e["event"] == "submission_transport_decoded" for e in run.events) == 2
