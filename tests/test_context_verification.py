from datetime import date

import pytest

from argus.context_verification import compare_context, contextual_premise
from argus.corpus import Corpus
from test_claim_ledger import make_draft
from test_corpus import FixtureEncoder, entry


class RecordingJudge:
    def __init__(self):
        self.premises = []

    def predict(self, premise, hypothesis):
        self.premises.append((premise, hypothesis))
        return "entailment" if "Source publication date" in premise else "neutral"


def test_context_comparison_does_not_authorize_publication(tmp_path):
    reader, draft, sha = make_draft(tmp_path)
    judge = RecordingJudge()
    result = compare_context(draft, reader, judge, trace_sha256=sha, verifier={"model": "fixture"})
    for record in result["claims"]:
        assert record["baseline_assessment"] == "insufficient_evidence"
        assert record["cited"][0]["passage_only"] == "neutral"
        assert record["cited"][0]["passage_plus_publication_date"]["label"] == "entailment"
        assert record["publication_status"] == "withheld_pending_contextual_verification"
        assert record["additional_candidates"] == []
    assert any("not necessarily the event date" in text for text, _ in judge.premises)
    assert draft["report"]["status"] == "unverified_draft"
    assert contextual_premise({"publication_date": "2026-01-01", "title": "Title", "text": "Text"}).endswith("Text")


def test_separate_retrieval_respects_snapshot_and_cutoff(tmp_path):
    reader, draft, sha = make_draft(tmp_path)
    writer = Corpus(reader.path)
    earlier = tmp_path / "earlier.html"
    earlier.write_text("<p>Graphite production is reported.</p>")
    writer.ingest(entry(earlier, split="development", publication_date=date(2025, 1, 1)), FixtureEncoder())
    later = tmp_path / "later.html"
    later.write_text("<p>Graphite is shipped from Australia.</p>")
    writer.ingest(entry(later, split="development", publication_date=date(2026, 12, 1)), FixtureEncoder())
    # Fictional modified trace payload to exercise date/snapshot filters.
    draft["snapshot"] = 3
    draft["as_of"] = "2026-06-01"
    result = compare_context(draft, reader, RecordingJudge(), trace_sha256=sha, verifier={"model": "fixture"})
    for record in result["claims"]:
        assert {candidate["citation"]["document_id"] for candidate in record["additional_candidates"]} == {"earlier"}
        assert not record["additional_candidates"][0]["same_family_as_citation"]
    draft["report"]["citations"]["E1"]["title"] = "Tampered"
    with pytest.raises(ValueError, match="provenance"):
        compare_context(draft, reader, RecordingJudge(), trace_sha256=sha, verifier={"model": "fixture"})
