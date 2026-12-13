import asyncio
import json

import pytest

from argus.claim_ledger import build_ledger, ledger_checksum_valid, read_accepted_trace, write_ledger
from argus.corpus import Corpus
from argus.investigator import DraftInput, InvestigationRun, write_trace
from test_corpus import FixtureEncoder, entry


class Judge:
    def predict(self, premise, hypothesis):
        return "entailment" if hypothesis == "The release mentions graphite." else "neutral"


def make_draft(tmp_path):
    source = tmp_path / "source.html"
    source.write_text("<p>Graphite.</p>", encoding="utf-8")
    corpus = Corpus(tmp_path / "corpus.sqlite3")
    corpus.ingest(entry(source, split="development"), FixtureEncoder())
    reader = Corpus(corpus.path, read_only=True)
    run = InvestigationRun(reader, 1)
    asyncio.run(run.search("bm25", "graphite", 2))
    run.submit(DraftInput(findings=[
        {"claim": "The release mentions graphite.", "references": ["E1"]},
        {"claim": "The graphite is from Australia.", "references": ["E1"]},
    ], gaps=[]))
    trace = write_trace({"run_id": run.run_id, "snapshot": 1, "as_of": None,
                         "reason": "draft_accepted", "report": run.report, "events": run.events}, tmp_path)
    draft, sha = read_accepted_trace(trace)
    return reader, draft, sha


def test_ledger_binds_assessments_and_withholds_all_publication(tmp_path):
    reader, draft, sha = make_draft(tmp_path)
    ledger = build_ledger(draft, reader, Judge(), trace_sha256=sha, verifier={"model": "fixture"})
    assert [r["assessment"] for r in ledger["claims"]] == ["textual_support", "insufficient_evidence"]
    assert all(r["publication_status"] == "withheld_pending_contextual_verification" for r in ledger["claims"])
    assert len({r["claim_id"] for r in ledger["claims"]}) == 2
    assert ledger_checksum_valid(ledger)
    path = tmp_path / "ledger.json"
    write_ledger(ledger, path)
    assert json.loads(path.read_text()) == ledger
    with pytest.raises(FileExistsError):
        write_ledger(ledger, path)
    ledger["claims"][0]["assessment"] = "changed"
    assert not ledger_checksum_valid(ledger)


def test_ledger_rejects_tampered_provenance(tmp_path):
    reader, draft, sha = make_draft(tmp_path)
    draft["report"]["citations"]["E1"]["publication_date"] = "2024-01-01"
    with pytest.raises(ValueError, match="provenance"):
        build_ledger(draft, reader, Judge(), trace_sha256=sha, verifier={"model": "fixture"})
