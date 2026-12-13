"""Fictional checkpoint integrity tests; not a live agent evaluation."""
import asyncio

from argus.corpus import Corpus
from argus.investigator import DraftInput, Finding, InvestigationRun, investigation_tools
from test_corpus import FixtureEncoder, entry


def make_run(tmp_path):
    source = tmp_path / "release.html"
    source.write_text("<main><p>Graphite.</p></main>", encoding="utf-8")
    path = tmp_path / "corpus.sqlite3"
    Corpus(path).ingest(entry(source, split="development"), FixtureEncoder())
    return InvestigationRun(Corpus(path, read_only=True), 1)


def test_checkpoint_is_optional_and_rejects_unknown_references(tmp_path):
    run = make_run(tmp_path)
    assert "save_finding" not in {tool.name for tool in investigation_tools(run)}
    tools = {tool.name: tool for tool in investigation_tools(run, checkpoints=True)}
    async def exercise():
        finding = {"claim": "The release mentions graphite.", "references": ["E1"]}
        assert (await tools["save_finding"].ainvoke({"finding": finding}))["status"] == "rejected"
        await tools["search_lexical"].ainvoke({"query": "graphite"})
        saved = await tools["save_finding"].ainvoke({"finding": finding})
        assert saved["status"] == "unverified_candidate_saved"
        duplicate = await tools["save_finding"].ainvoke({"finding": finding})
        assert duplicate["candidate_id"] == saved["candidate_id"]
        assert duplicate["status"] == "already_saved"
        partial = run.checkpoint_diagnostics("deadline")
        assert partial["status"] == "unverified_candidates_not_an_answer"
        assert partial["candidates"][0]["claim"] == finding["claim"]
        assert partial["citations"]["E1"]["text"] == "Graphite."
        assert run.report is None
        assert run.checkpoint_diagnostics("runtime_error") is None
        assert (await tools["withdraw_finding"].ainvoke({"candidate_id": saved["candidate_id"]}))["status"] == "discarded"
        assert run.checkpoint_diagnostics("deadline") is None
    asyncio.run(exercise())


def test_accepted_draft_is_not_modified_by_checkpoints(tmp_path):
    run = make_run(tmp_path)
    asyncio.run(run.search("bm25", "graphite", 2))
    finding = Finding(claim="An unsupported fictional claim.", references=["E1"])
    run.checkpoint(finding)
    result = run.submit(DraftInput(findings=[], gaps=["The requested detail is unresolved."]))
    assert result["status"] == "accepted_as_unverified_draft"
    assert run.report["findings"] == []
    assert run.checkpoint_diagnostics("deadline") is None
