import json

import pytest

from argus.retrieval_eval import DevelopmentCheck
from argus.retrieval_trace_audit import audit_trace
from test_claim_ledger import make_draft


def test_retrieved_coverage_survives_failed_submission(tmp_path):
    reader, draft, _ = make_draft(tmp_path)
    trace = next(tmp_path.glob("investigation-*.jsonl"))
    events = [json.loads(line) for line in trace.read_text().splitlines()]
    check = DevelopmentCheck.model_validate({"case_id": "test", "question": "What?",
        "required": [[{"document": "source", "terms": ["Graphite"]}]]})
    events[0]["question"] = check.question
    row = audit_trace(events, check, reader)
    assert row["retrieved_coverage"] == row["cited_coverage"] == 1
    events[-1].update(report=None, reason="model_budget")
    row = audit_trace(events, check, reader)
    assert row["retrieved_coverage"] == 1 and row["cited_coverage"] == 0


def test_audit_rejects_bad_offsets(tmp_path):
    reader, draft, _ = make_draft(tmp_path)
    events = [json.loads(line) for line in next(tmp_path.glob("investigation-*.jsonl")).read_text().splitlines()]
    check = DevelopmentCheck.model_validate({"case_id": "test", "question": "What?",
        "required": [[{"document": "source", "terms": ["Graphite"]}]]})
    events[0]["question"] = check.question
    next(e for e in events if e["event"] == "search")["hits"][0]["span_end"] = 100000
    with pytest.raises(ValueError, match="offsets"):
        audit_trace(events, check, reader)
