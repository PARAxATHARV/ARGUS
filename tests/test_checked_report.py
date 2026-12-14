import asyncio
from copy import deepcopy

import pytest

from argus.claim_ledger import digest
from argus.facet_scoring import score_case
from argus.investigator import InvestigationRun
from argus.report_verification import CheckedRun, CheckedDraftInput, FacetInput
from test_claim_ledger import make_draft, Judge


def fixture(tmp_path):
    reader, draft, _ = make_draft(tmp_path)
    run = CheckedRun(reader, 1, retrieval_mode="adaptive")
    run.judge = Judge()
    run.evidence.update(deepcopy(draft["report"]["citations"]))
    run.update_facets(FacetInput(facets=[{"facet_id":"F1", "requested":"Material",
        "state":"open", "references":["E1"], "depends_on":[]}]))
    return reader, run, draft


def proposal(text):
    return CheckedDraftInput(findings=[{"claim": text, "references":["E1"], "facet_id":"F1"}], gaps=[])


def test_checked_proposal_open_then_rechecked_and_withheld(tmp_path):
    _, run, _ = fixture(tmp_path)
    start = run.started
    run.model_calls = 2
    run.tool_calls = 3
    first = asyncio.run(run.propose(proposal("The graphite is from Australia.")))
    assert first["status"] == "repair_requested" and run.report is None
    second = asyncio.run(run.propose(proposal("The release mentions graphite.")))
    assert second["status"] == "closed"
    assert run.report["supported_facts"] == [] and run.report["status"] == "abstained"
    assert run.started == start and run.model_calls == 2 and run.tool_calls == 3
    assert run.verifier_pairs == 2
    assert run.proposals[0]["claims"][0]["claim_id"] != run.proposals[1]["claims"][0]["claim_id"]


def test_checked_rejects_bad_reference_and_verifier_failure(tmp_path):
    _, run, _ = fixture(tmp_path)
    invalid = CheckedDraftInput(findings=[{"claim":"Claim", "references":["E9"],"facet_id":"F1"}], gaps=[])
    assert asyncio.run(run.propose(invalid))["status"] == "rejected"
    class Failed:
        def predict(self, *args):
            raise OSError("fixture failure")
    run.judge = Failed()
    asyncio.run(run.propose(proposal("The release mentions graphite.")))
    assert run.report["assessment_reason"] == "verification_unavailable"
    assert run.report["supported_facts"] == []


def test_facet_correctness_separate_from_evidence_coverage(tmp_path):
    reader, _, draft = fixture(tmp_path)
    output = {**draft, "question":"What material?", "reason":"draft_accepted"}
    citation = draft["report"]["citations"]["E1"]
    gold = {"id":"fixture", "question":output["question"], "as_of":None, "claims":[
        {"atom_id":"A1", "claim":"The release mentions graphite.", "evidence_sets":[[citation]]}]}
    grade = {"case_id":"fixture", "output_sha256":digest(output), "reviewer":"fixture reviewer",
             "review_note":"Fictional test.", "emitted":[
                 {"index":0,"judgment":"correct","atom_ids":["A1"],"semantic_citation_support":True},
                 {"index":1,"judgment":"unsupported","atom_ids":[],"semantic_citation_support":False}]}
    result = score_case(gold, output, grade, reader)
    assert result["required_facets_correct_and_sufficiently_cited"]["value"] == 1
    assert result["factual_precision"]["value"] == .5
    grade["emitted"][0]["judgment"] = "incorrect"
    result = score_case(gold, output, grade, reader)
    assert result["citation_set_coverage"]["value"] == 1
    assert result["required_facets_correct_and_sufficiently_cited"]["value"] == 0
