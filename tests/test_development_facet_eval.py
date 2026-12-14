from argus.facet_scoring import retrieval_stages, stage_scores
from argus.development_facet_eval import aggregate
from test_claim_ledger import make_draft


def test_stages_separate_candidate_and_returned(tmp_path):
    reader, draft, _ = make_draft(tmp_path)
    citation = draft["report"]["citations"]["E1"]
    span = {k: citation[k] for k in ("document_id", "evidence_id", "span_start", "span_end")}
    output = {"events": [{"event":"search", "diagnostics":{"candidate_spans":[span],
                    "reranked_spans":[span]}, "hits":[]}]}
    stages = retrieval_stages(output, reader, 1, None)
    scores = stage_scores([{"atom_id":"A1","evidence_sets":[[citation]]}], stages)
    assert scores["candidate"]["coverage"]["value"] == 1
    assert scores["returned"]["coverage"]["value"] == 0
    output["events"][0]["diagnostics"].pop("candidate_spans")
    assert retrieval_stages(output, reader, 1, None)["candidate"] is None


def test_aggregate_uses_actual_denominators():
    from argus.facet_scoring import rate
    keys = ("required_facets_correct_and_sufficiently_cited", "factual_recall", "factual_precision",
            "incorrect_or_unsupported_rate", "citation_set_coverage")
    rows = [{**{k:rate(1,2) for k in keys}, "timeout":False, "failure":False, "elapsed_seconds":2},
            {**{k:rate(0,0) for k in keys}, "timeout":True, "failure":True, "elapsed_seconds":90}]
    result = aggregate(rows)
    assert result[keys[0]]["value"] == .5
    assert result["timeout_rate"]["value"] == .5
