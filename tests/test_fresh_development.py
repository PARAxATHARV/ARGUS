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


def test_alternate_endpoint_preserves_source_markers_and_family():
    from argus.fresh_development import endpoint_candidates
    row = {"source_url": "https://example.org/original", "format": "html",
           "source_family": "same-event", "html_selector": "#article", "markers": ["Graphite"],
           "limitations": "Original scope.", "alternatives": [
               {"label": "Publisher attachment", "source_url": "https://example.org/attachment",
                "format": "pdf", "accept": "application/pdf"}]}
    primary, alternative = list(endpoint_candidates(row))
    assert primary["html_selector"] == "#article"
    assert "html_selector" not in alternative
    assert alternative["markers"] == primary["markers"]
    assert alternative["source_family"] == primary["source_family"]
    assert alternative["source_url"] == "https://example.org/attachment"
    assert "https://example.org/original" in alternative["limitations"]


def test_preparation_preserves_failed_primary_and_records_alternate(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    from argus import fresh_development as module

    root = tmp_path / "stage"
    raw = root / "raw"
    raw.mkdir(parents=True)
    bad = b"<main><p>Wrong response.</p></main>"
    primary = raw / "sample.html"
    primary.write_bytes(bad)
    row = {"document_id": "sample", "format": "html", "title": "Sample",
           "issuer": "Fixture", "source_url": "https://example.org/original",
           "publication_date": "2020-01-01", "license": "Fixture", "access": "local_only",
           "source_family": "sample-family", "split": "development", "markers": ["Graphite"],
           "alternatives": [{"label": "Official alternate", "source_url": "https://example.org/alternate",
                             "format": "html"}]}
    catalog = tmp_path / "catalog.json"
    catalog.write_text(json.dumps([row]))
    class Response:
        headers = {"Content-Type": "text/html"}
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def read(self, size):
            return b"<main><p>Graphite.</p></main>"
        def geturl(self):
            return "https://example.org/alternate"
    monkeypatch.setattr(module, "urlopen", lambda req, timeout: Response())
    args = SimpleNamespace(root=root, catalog=catalog, local_only=False,
                           manual_retrieved_date=date(2026, 12, 14))
    assert module.prepare(args) == 0
    assert primary.read_bytes() == bad
    manifest = json.loads((root / "manifest.jsonl").read_text())
    assert manifest["source_url"] == "https://example.org/alternate"
    assert manifest["path"] == "raw/sample.alt-1.html"
    assert manifest["source_family"] == "sample-family"
    receipt = json.loads((raw / "sample.alt-1.html.receipt.json").read_text())
    assert receipt["catalog_url"] == row["source_url"]
    assert receipt["sha256"] == manifest["expected_sha256"]


def test_catalog_alternate_records_excerpt_issuer_and_scope():
    from argus.fresh_development import endpoint_candidates
    row = {"source_url":"https://example.org/original","format":"html",
           "issuer":"Original issuer","source_family":"same-event","markers":["Graphite"],
           "alternatives":[{"label":"Partner excerpt","format":"html",
                            "source_url":"https://example.org/excerpt",
                            "issuer":"Partner","limitations":"Partial excerpt, not full release."}]}
    original, alternate = list(endpoint_candidates(row))
    assert "limitations" not in original
    assert alternate["issuer"] == "Partner"
    assert alternate["source_family"] == original["source_family"]
    assert alternate["markers"] == original["markers"]
    assert alternate["limitations"].startswith("Partial excerpt, not full release.")
    assert original["issuer"] == "Original issuer"
