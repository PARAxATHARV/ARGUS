from datetime import date

import pytest

from argus.fresh_development import inspect_bytes, suggest_spans


def test_source_preflight_preserves_bytes_and_checks_expected_content(tmp_path):
    path = tmp_path / "source.html"
    path.write_text("<main><p>Graphite from a fictional site.</p></main>")
    row = {"document_id":"fixture-source","format":"html","title":"Fictional report",
           "issuer":"Fixture","source_url":"https://example.org/report","publication_date":"2020-01-01",
           "license":"Fixture","access":"local_only","source_family":"fixture",
           "split":"development","markers":["Graphite"]}
    entry, spans = inspect_bytes(row, path, date(2026, 12, 14))
    assert entry.expected_sha256 and spans[0].text == "Graphite from a fictional site."
    row["markers"] = ["Not present"]
    with pytest.raises(ValueError, match="Expected content absent"):
        inspect_bytes(row, path, date(2026, 12, 14))


def test_review_hint_preserves_original_offsets_and_does_not_invent_text():
    source = {"evidence_id":"e","document_id":"d","sha256":"s","anchor":"section:1",
              "metadata":{"title":"Title","source_url":"https://example.org","publication_date":"2020-01-01"},
              "text":"First paragraph. Copper\n  concentrate. End."}
    result = suggest_spans([source], ["copper concentrate"])[0]
    assert result["text"] == source["text"][result["span_start"]:result["span_end"]]
    assert not suggest_spans([source], ["lithium"])
