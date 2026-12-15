import json
from datetime import date
from time import monotonic
from unittest.mock import Mock, call as mock_call, patch
from urllib.parse import parse_qs, urlsplit

import pytest
from langchain_core.messages import AIMessage

from argus.chat_agent import ChatOptions
from argus.agent import Limits
from argus.web_search import (BraveSearch, WebError, configured_provider, public_url, read_public_page,
                              request_public_page, resolve_public, search_results)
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


def test_brave_request_and_discovery_results():
    assert configured_provider({"ARGUS_WEB_PROVIDER": "brave"}) is None
    assert configured_provider({"ARGUS_WEB_PROVIDER": "brave", "TAVILY_API_KEY": "test-key"}) is None
    provider = configured_provider({"ARGUS_WEB_PROVIDER": "brave", "BRAVE_SEARCH_API_KEY": "  fake-key  "})
    assert isinstance(provider, BraveSearch)
    assert "fake-key" not in repr(provider)
    response = {"type": "search", "web": {"results": [
        {"url": "https://example.com/report#first", "title": "Discovery title", "description": "Provider-only text",
         "page_age": "2024-06-01T00:00:00"},
        {"url": "https://example.com/report", "title": "Duplicate"},
        {"url": "http://127.0.0.1/admin", "title": "Private address"},
    ]}}
    with patch("argus.web_search.provider_json", return_value=response) as request:
        results = search_results(provider, "graphite & battery", 3, date(2024, 5, 1))
    sent = request.call_args.args[0]
    parts = urlsplit(sent.full_url)
    assert (parts.scheme, parts.netloc, parts.path) == ("https", "api.search.brave.com", "/res/v1/web/search")
    assert parse_qs(parts.query) == {"q": ["graphite & battery"], "count": ["6"], "result_filter": ["web"],
                                    "text_decorations": ["false"]}
    assert sent.get_header("X-subscription-token") == "fake-key"
    assert results == [{"source_url": "https://example.com/report", "title": "Discovery title"}]
    with patch("argus.web_search.provider_json", return_value={"type": "search"}) as request:
        assert provider.search("graphite", 1, None) == []
        request.assert_called_once()


@pytest.mark.parametrize("cutoff, expects_citation", [(None, True), (date(2024, 6, 1), True),
                                                    (date(2024, 5, 1), False)])
def test_brave_requires_publisher_read_and_persists_only_publisher_evidence(tmp_path, cutoff, expects_citation):
    results = [{"url": "https://example.com/report", "title": "Transient discovery title",
                "description": "Transient Brave snippet", "page_age": "2024-04-01"}]
    submit = {"items": [{"text": "The release discusses graphite.", "refs": [1]}], "gaps": []} if expects_citation else {
        "items": [], "gaps": ["No eligible publication was available."]}
    answers = [call("search_web", {"query": "graphite"}), call("read_web_source", {"ref": "W9"}, 2),
               call("read_web_source", {"ref": "W1"}, 3), call("submit_research", submit, 4)]
    page = ('<title>Publisher title</title><meta property="article:published_time" content="2024-06-01">'
            '<article>The release discusses graphite.</article>')
    class Judge:
        def predict_pairs(self, pairs):
            return ["entailment" if claim in excerpt else "neutral" for excerpt, claim in pairs]

    with (patch("argus.web_search.provider_json", return_value={"type": "search", "web": {"results": results}}),
          patch("argus.agent_tools.model_resource", return_value=Judge()),
          patch("argus.agent_tools.read_public_page",
                return_value=("https://example.com/report", page, "text/html")) as read):
        store, chat, user, (text, data) = run_turn(tmp_path, ScriptedModel(answers=answers),
                                                  ChatOptions(web=True, cutoff=cutoff), provider=BraveSearch("fake-key"),
                                                  automatic_verification=True)
    read.assert_called_once_with("https://example.com/report")
    assert data["kind"] == "research"
    assert bool(data["sources"]) == expects_citation
    if expects_citation:
        assert data["sources"][1]["publication_date"] == "2024-06-01"
        assert data["items"][0]["checks"] == {1: "entailment"}
        assert data["web_status"] is None
    else:
        assert "no eligible publisher page" in data["web_status"]
    store.add_reply(chat, user["id"], text, data)
    with store.connect() as conn:
        citations = [json.loads(row["data"]) for row in conn.execute("SELECT data FROM citations")]
    assert [citation["title"] for citation in citations] == (["Publisher title"] if expects_citation else [])
    persisted = json.dumps([citations, store.messages(chat)])
    assert "Transient Brave snippet" not in persisted
    assert "Transient discovery title" not in persisted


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


def test_publisher_request_retries_another_validated_address_with_same_tls_host():
    first, second = Mock(), Mock()
    first.getresponse.side_effect = TimeoutError
    with (patch("argus.web_search.resolve_public", return_value=("93.184.215.14", "2606:4700::1111")),
          patch("argus.web_search.socket.create_connection", side_effect=[Mock(), Mock()]) as dial,
          patch("argus.web_search.ssl.create_default_context") as context,
          patch("argus.web_search.http.client.HTTPSConnection", side_effect=[first, second])):
        connection, response = request_public_page(urlsplit("https://example.com/report"), monotonic() + 9)

    assert connection is second and response is second.getresponse.return_value
    assert [entry.args[0] for entry in dial.call_args_list] == [("93.184.215.14", 443), ("2606:4700::1111", 443)]
    assert all(0 < entry.args[1] <= 3 for entry in dial.call_args_list)
    assert [entry.kwargs["server_hostname"] for entry in context.return_value.wrap_socket.call_args_list] == [
        "example.com", "example.com"]
    first.close.assert_called_once()


def test_publisher_redirect_rejects_private_addresses_before_request():
    connection, response = Mock(), Mock()
    response.__enter__ = Mock(return_value=response)
    response.__exit__ = Mock(return_value=False)
    response.status = 302
    response.getheader.return_value = "https://127.0.0.1/report"
    with patch("argus.web_search.request_public_page", return_value=(connection, response)) as request:
        with pytest.raises(WebError, match="public"):
            read_public_page("https://example.com/report")
    request.assert_called_once()
    connection.close.assert_called_once()


def test_brave_prioritizes_other_hosts_and_opens_a_working_backup(tmp_path):
    results = [{"url": "https://slow.example.com/one", "title": "First lead"},
               {"url": "https://slow.example.com/two", "title": "Same publisher"},
               {"url": "https://publisher.example.com/report", "title": "Working publisher"}]
    answers = [call("search_web", {"query": "graphite", "limit": 2}),
               call("read_web_source", {"ref": "W1", "alternatives": ["W2"]}, 2),
               call("read_web_source", {"ref": "W1"}, 3),
               call("submit_research", {"items": [{"text": "The release discusses graphite.", "refs": [1]}],
                                        "gaps": []}, 4)]
    document = ("https://publisher.example.com/report",
                "<title>Publisher title</title><article>The release discusses graphite.</article>", "text/html")
    with (patch("argus.web_search.provider_json", return_value={"type": "search", "web": {"results": results}}),
          patch("argus.agent_tools.read_public_page", side_effect=[WebError("Publisher page timed out"), document]) as read):
        _, _, _, (text, data) = run_turn(tmp_path, ScriptedModel(answers=answers), ChatOptions(web=True),
                                          provider=BraveSearch("fake-key"))
    assert text == "The release discusses graphite. [1]"
    assert data["sources"][1]["source_url"] == document[0]
    assert data["web_status"] is None
    assert read.call_args_list == [mock_call("https://slow.example.com/one"),
                                   mock_call("https://publisher.example.com/report")]


def test_failed_publisher_research_uses_final_call_to_submit_gap(tmp_path):
    results = [{"url": "https://slow.example.com/one", "title": "Unopened lead"}]
    answers = [call("search_web", {"query": "graphite"}), call("read_web_source", {"ref": "W1"}, 2),
               call("submit_research", {"items": [], "gaps": ["The publisher was unavailable."]}, 3)]
    with (patch("argus.web_search.provider_json", return_value={"type": "search", "web": {"results": results}}),
          patch("argus.agent_tools.read_public_page", side_effect=WebError("Publisher page timed out"))):
        _, _, _, (text, data) = run_turn(tmp_path, ScriptedModel(answers=answers), ChatOptions(web=True),
                                        provider=BraveSearch("fake-key"), limits=Limits(3, 5, 10))
    assert data["sources"] == {}
    assert data["reason"] == "research_submitted"
    assert "publisher" in data["web_status"] and "timed out" in data["web_status"]
    assert "unavailable" in text
    assert any(e["event"] == "web_finalization_turn" for e in data["events"])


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
    assert data["web_status"] == "Web search rate limit reached"
    assert any(e["event"] == "capability_error" for e in data["events"])


def test_auto_offers_live_web_without_making_a_request_for_a_greeting(tmp_path):
    model = ScriptedModel(answers=[AIMessage(content="Hello there."), AIMessage(content="KEEP")])
    with patch("argus.web_search.provider_json") as request:
        _, _, _, (text, data) = run_turn(tmp_path, model, ChatOptions(web=True),
                                          question="Hello", provider=BraveSearch("fixture-key"))
    assert text == "Hello there."
    assert data["web_access"] == "Available"
    assert "search_web" in data["events"][0]["tools"]
    assert sum(e["event"] == "web_decision_review" for e in data["events"]) == 1
    request.assert_not_called()


@pytest.mark.parametrize("mode", ["General conversation", "Local research"])
def test_offline_modes_ignore_web_permission_even_with_provider(tmp_path, mode):
    with patch("argus.web_search.provider_json") as request:
        _, _, _, (_, data) = run_turn(tmp_path, ScriptedModel(answers=[AIMessage(content="Local reply.")]),
                                       ChatOptions(mode=mode, web=True), provider=BraveSearch("fixture-key"))
    assert data["web_access"] == "Off for this turn"
    assert "search_web" not in data["events"][0]["tools"]
    assert not any(e["event"] == "web_decision_review" for e in data["events"])
    request.assert_not_called()


def test_qwen_can_recover_web_search_from_a_tool_free_draft(tmp_path):
    results = [{"url": "https://example.com/weather", "title": "Forecast discovery"}]
    answers = [AIMessage(content="I do not have the live forecast."),
               call("search_web", {"query": "Mannheim weather today"}),
               call("read_web_source", {"ref": "W1"}, 2),
               call("submit_research", {"items": [{"text": "The bulletin reports cloudy weather.", "refs": [1]}],
                                        "gaps": []}, 3)]
    page = "<title>Publisher bulletin</title><article>The bulletin reports cloudy weather.</article>"
    with (patch("argus.web_search.provider_json", return_value={"type": "search", "web": {"results": results}}) as get,
          patch("argus.agent_tools.read_public_page", return_value=("https://example.com/weather", page, "text/html"))):
        _, _, _, (text, data) = run_turn(tmp_path, ScriptedModel(answers=answers), ChatOptions(web=True),
                                          question="What's weather like today in Mannheim?", provider=BraveSearch("fixture-key"))
    assert text == "The bulletin reports cloudy weather. [1]"
    assert data["sources"][1]["title"] == "Publisher bulletin"
    assert sum(e["event"] == "web_decision_review" for e in data["events"]) == 1
    get.assert_called_once()
