from argus.investigation_model_benchmark import summarize_case, summarize
from argus.retrieval_eval import DevelopmentCheck
from test_claim_ledger import make_draft


def test_cited_group_coverage_is_not_semantic_accuracy(tmp_path):
    reader, draft, _ = make_draft(tmp_path)
    check = DevelopmentCheck.model_validate({
        "case_id": "fictional", "question": "What is mentioned?",
        "required": [[{"document": "source", "terms": ["Graphite"]}]],
    })
    result = {**draft, "reason": "draft_accepted", "events": [
        {"event": "model_call"}, {"event": "tool_call"},
        {"event": "search", "hits": [{"reference": "E1"}]},
    ]}
    row = summarize_case(check, result, reader, 2.0)
    assert row["complete_cited_evidence_set"]
    assert row["cited_references"] == 1
    assert row["unique_retrieved_references"] == 1
    assert row["semantic_review"] == "pending"
    assert summarize([row])["semantic_accuracy"] is None


def test_failure_stays_in_benchmark_denominator(tmp_path):
    reader, draft, _ = make_draft(tmp_path)
    check = DevelopmentCheck.model_validate({
        "case_id": "fictional", "question": "What is mentioned?",
        "required": [[{"document": "source", "terms": ["Graphite"]}]],
    })
    result = {**draft, "report": None, "reason": "deadline", "events": []}
    row = summarize_case(check, result, reader, 90.0)
    assert not row["accepted_draft"]
    assert row["cited_evidence_coverage"] == 0
    assert summarize([row])["stop_reasons"] == {"deadline": 1}
