import pytest

from argus.agent import FixtureRun, Limits, ReportInput, RunStop, case_passed, fixture_tools
from argus.fixture import CASES, RECORDS


def test_submission_requires_visible_evidence_and_verbatim_quotes():
    run = FixtureRun(RECORDS)
    citation = {"evidence_id": "F001", "quote": RECORDS[0].quote}
    draft = ReportInput(citations=[citation], missing_evidence=False)
    assert run.submit(draft)["status"] == "rejected"
    run.lookup("alder-17")
    wrong = ReportInput(citations=[{**citation, "quote": "A made-up quote"}], missing_evidence=False)
    assert run.submit(wrong)["status"] == "rejected"
    assert run.submit(draft)["status"] == "accepted"
    with pytest.raises(RunStop, match="published"):
        run.lookup("CINDER-Q79")


def test_malformed_tool_arguments_do_not_modify_the_run():
    run = FixtureRun(RECORDS)
    submit = fixture_tools(run)[-1]
    outcome = submit.invoke({"evidence_ids": "incorrect type", "missing_evidence": False})
    assert "Invalid arguments" in outcome
    assert run.report is None
    assert not run.events


def test_report_tool_attaches_exact_source_quotes_and_rejects_unseen_ids():
    run = FixtureRun(RECORDS)
    assert run.submit_ids(["F001"], missing_evidence=False)["status"] == "rejected"
    run.lookup("ALDER-17")
    assert run.submit_ids(["F001"], missing_evidence=False)["status"] == "accepted"
    assert run.report.citations[0].quote == RECORDS[0].quote


def test_missing_record_does_not_make_other_records_visible():
    run = FixtureRun(RECORDS[1:])
    assert run.lookup("ALDER-17")["status"] == "missing"
    assert run.read("F002")["status"] == "unseen_id"
    assert run.submit(ReportInput(citations=[], missing_evidence=True))["status"] == "accepted"


def test_deadline_prevents_publication():
    run = FixtureRun(RECORDS, limits=Limits(seconds=1))
    run.started -= 2
    with pytest.raises(RunStop, match="deadline"):
        run.submit(ReportInput(citations=[], missing_evidence=True))
    assert run.report is None


def test_dependency_grader_requires_retrieval_in_evidence_order():
    case = CASES["dependent"]
    events = [
        {"event": "lookup", "key": "ALDER-17", "evidence_id": "F001"},
        {"event": "lookup", "key": "CINDER-Q79", "evidence_id": "F002"},
    ]
    result = {
        "reason": "published",
        "report": {"citations": [{"evidence_id": "F001"}, {"evidence_id": "F002"}],
                   "missing_evidence": False},
        "events": events,
    }
    assert case_passed(case, result)
    assert not case_passed(case, {**result, "events": events[::-1]})
