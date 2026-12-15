import json
from datetime import date
from unittest.mock import patch

import pytest

from argus.chat_agent import ChatOptions
from argus.web_search import WebError, configured_provider, public_url, resolve_public, search_results
from test_chat import ScriptedModel, call, run_turn
from test_enhanced_search import population


class Provider:
    def search(self, query, limit, cutoff):
        return [{"url": "https://example.com/report#intro", "title": "Current report",
                 "content": "The release reports a graphite forecast.", "published_date": "2024-11-18"},
                {"url": "https://example.com/report", "title": "Same article", "content": "duplicate",
                 "published_date": "2024-11-18"},
                {"url": "https://example.com/undated", "content": "undated"},
                {"url": "http://127.0.0.1/admin", "content": "unsafe"}]


def test_adapter_handles_order_duplicates_missing_dates_and_unconfigured():
    assert not configured_provider({})
    assert not configured_provider({"ARGUS_WEB_PROVIDER": "searxng", "ARGUS_SEARXNG_URL": "file:///tmp"})
    assert configured_provider({"ARGUS_WEB_PROVIDER": "searxng", "ARGUS_SEARXNG_URL": "http://localhost:8888"})
    provider = configured_provider({"TAVILY_API_KEY": "test-key"})
    with patch("argus.web_search.provider_request", return_value=[]) as request:
        provider.search("graphite", 2, date(2024, 12, 1))
        sent = request.call_args.args[0]
        assert sent.full_url == "https://api.tavily.com/search"
        assert json.loads(sent.data)["end_date"] == "2024-12-01"
        assert sent.get_header("Authorization") == "Bearer test-key"
    assert len(search_results(Provider(), "graphite", 4, date(2024, 12, 1))) == 1
    assert len(search_results(Provider(), "graphite", 4, None)) == 2
    assert not search_results(Provider(), "graphite", 4, date(2024, 1, 1))


@pytest.mark.parametrize("url", ["http://127.0.0.1/x", "http://[::1]/", "file:///tmp/test",
    "https://example.com:8443/", "https://user@example.com/", "https://localhost/",
    "https://example.com\\@127.0.0.1/", "http://192.168.10.2/"])
def test_public_page_urls_reject_ineligible_destination(url):
    with pytest.raises(WebError):
        public_url(url)


def test_resolver_rejects_mixed_public_and_local_answers():
    records = [(2, 1, 6, "", ("93.184.215.14", 443)), (2, 1, 6, "", ("127.0.0.1", 443))]
    with patch("argus.web_search.socket.getaddrinfo", return_value=records):
        with pytest.raises(WebError, match="public"):
            resolve_public("example.com", 443)


def test_model_can_combine_web_and_local_and_read_exact_web_page(tmp_path):
    corpus, _ = population(tmp_path)
    answers = [
        call("search_local", {"query": "graphite", "method": "bm25", "rerank": False, "top_k": 1}),
        call("search_web", {"query": "graphite report", "limit": 1}, 2),
        call("read_web_source", {"ref": 2}, 3),
        call("submit_research", {"items": [
            {"text": "Both records concern graphite.", "refs": [1, 3], "kind": "interpretation"}],
            "gaps": []}, 4),
    ]
    page = '<title>Report</title><article>The public page concerns graphite.</article>'
    with patch("argus.agent_tools.read_public_page", return_value=("https://example.com/report", page, "text/html")):
        _, _, _, (_, data) = run_turn(tmp_path, ScriptedModel(answers=answers), ChatOptions(web=True),
                                     db=corpus.path, provider=Provider())
    assert data["kind"] == "research"
    assert [source["origin"] for source in data["sources"].values()] == ["local", "web"]
    assert data["sources"][3]["text"] == "The public page concerns graphite."
    assert data["sources"][3]["publication_date"] is None
    assert sum(e["event"] == "web_request" for e in data["events"]) == 2


def test_provider_failure_has_no_fabricated_results(tmp_path):
    class Broken:
        def search(self, *args):
            raise WebError("Web search rate limit reached")
    answers = [call("search_web", {"query": "public query"}),
               call("submit_research", {"items": [], "gaps": ["The web provider did not return results."]}, 2)]
    _, _, _, (text, data) = run_turn(tmp_path, ScriptedModel(answers=answers), ChatOptions(web=True), provider=Broken())
    assert not data["sources"]
    assert "did not return" in text
    assert any(e["event"] == "capability_error" for e in data["events"])
