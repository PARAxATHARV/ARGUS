import asyncio
from datetime import date

from argus.corpus import Corpus
from argus.investigator import InvestigationRun, investigation_tools
from argus.relation_extraction import Relation, candidates, ground_relation
from argus.relationships import RelationshipIndex, publish_graph
from argus.unified_retrieval import names_in, parent_context, retrieve_unified
from test_corpus import FixtureEncoder, entry


class Ranker:
    key = "fictional-ranker"

    def __init__(self):
        self.calls = []

    def scores(self, query, passages):
        self.calls.append((query, passages))
        return [float("owns" in p) for p in passages]


def fixture(tmp_path):
    corpus = Corpus(tmp_path / "corpus.sqlite3")
    encoder = FixtureEncoder()
    for name, text, day in [
        ("deal", "Graphite Works signed a supply agreement with Motor Group in 2024.", date(2024, 1, 1)),
        ("mine", "Graphite Works owns Valley Mine.", date(2024, 2, 1)),
        ("later", "Valley Mine production is reported.", date(2025, 1, 1)),
    ]:
        p = tmp_path / (name + ".html")
        p.write_text("<p>" + text + "</p>")
        corpus.ingest(entry(p, split="development", publication_date=day), encoder)
    windows = {w["document_id"]: w for w in candidates(corpus, 3, ["deal", "mine"], 1)}
    edges = [
        ground_relation(windows["deal"], Relation(subject="Graphite Works", predicate="supply_agreement",
                                                  object="Motor Group", time_text="2024"), {}),
        ground_relation(windows["mine"], Relation(subject="Graphite Works", predicate="owns",
                                                  object="Valley Mine", time_text=""), {}),
    ]
    assert all(edges)
    publish_graph(corpus, 3, "test", {"aliases": []}, edges, [])
    return corpus, encoder, RelationshipIndex.open(corpus, 3)


def test_unified_runs_all_stages_and_returns_complete_candidate_path(tmp_path):
    corpus, encoder, graph = fixture(tmp_path)
    ranker = Ranker()
    day = date(2024, 12, 31)
    result = retrieve_unified(corpus, "Motor Group Valley Mine connection", encoder=encoder,
                              reranker=ranker, graph=graph, snapshot=3, as_of=day)
    diagnostic = result["diagnostics"]
    assert diagnostic["lexical_candidates"] > 0 and diagnostic["dense_candidates"] == 2
    assert ranker.calls and diagnostic["reranked_candidates"] > 0
    assert diagnostic["graph"]["complete_returned_paths"] >= 1
    assert diagnostic["graph"]["returned_graph_hits"] >= 2
    for hit in result["hits"]:
        if "graph" in hit["retriever_ranks"]:
            assert hit["graph_assertions"]
            assert all("polarity" in edge and "modality" in edge for edge in hit["graph_assertions"])
    for hit in result["hits"]:
        original = corpus.inspect(hit["evidence_id"], snapshot=3, as_of=day)
        assert hit["text"] == original["text"][hit["span_start"]:hit["span_end"]]
        assert hit["document_id"] != "later"
    limited = retrieve_unified(corpus, "Motor Group Valley Mine connection", encoder=encoder,
                               reranker=ranker, graph=graph, snapshot=3, as_of=date(2024, 1, 31))
    assert limited["diagnostics"]["graph"]["complete_returned_paths"] <= 1
    assert {h["document_id"] for h in limited["hits"]} <= {"deal"}
    scoped = retrieve_unified(corpus, "Motor Group Valley Mine connection", encoder=encoder,
                              reranker=ranker, graph=graph, snapshot=3, source_format="csv")
    assert scoped["hits"] == [] and scoped["diagnostics"]["graph"]["candidate_count"] == 0


def test_parent_context_exact_and_no_reindexing(tmp_path):
    corpus, encoder, _ = fixture(tmp_path)
    hit = corpus.retrieve("graphite", "bm25", snapshot=3)["hits"][0]
    source = corpus.inspect(hit["evidence_id"], snapshot=3)
    start = hit["span_start"] + 2
    end = hit["span_end"] - 2
    child = {**hit, "span_start": start, "span_end": end, "text": source["text"][start:end]}
    parent = parent_context(corpus, child, 3, None)
    assert parent["child_span_start"] == start and parent["child_span_end"] == end
    assert parent["text"] == source["text"][parent["span_start"]:parent["span_end"]]
    assert parent["span_start"] < start and parent["span_end"] > end
    assert corpus.research_snapshot(None) == 3
    assert len(encoder.calls) == 3
    assert names_in("Motor Grouping", {"motor group": "Motor Group"}) == []


def test_unified_agent_exposes_one_retrieval_tool_and_cites_exact_parent(tmp_path):
    corpus, encoder, graph = fixture(tmp_path)
    reader = Corpus(corpus.path, read_only=True)
    run = InvestigationRun(reader, 3, graph=graph, retrieval_mode="unified")
    run.encoder = encoder
    run.reranker = Ranker()
    tools = {t.name: t for t in investigation_tools(run)}
    assert set(tools) == {"retrieve_evidence", "read_evidence", "submit_report"}
    response = asyncio.run(tools["retrieve_evidence"].ainvoke({"query": "Motor Group Valley Mine connection"}))
    assert response["status"] == "found"
    assert response["candidate_paths"]
    for hit in response["hits"]:
        citation = run.evidence[hit["reference"]]
        assert hit["text"] == citation["text"]
        original = reader.inspect(citation["evidence_id"], snapshot=3)
        assert hit["text"] == original["text"][citation["span_start"]:citation["span_end"]]
    assert asyncio.run(tools["retrieve_evidence"].ainvoke({"query": "Motor Group Valley Mine connection"}))["status"] == "repeated_query"
    assert run.events[-2]["diagnostics"]["reranked_candidates"] > 0


def test_agent_selected_methods_are_executed_without_hidden_fallback(tmp_path, monkeypatch):
    corpus, encoder, graph = fixture(tmp_path)
    original = corpus.retrieve
    calls = []

    def spy(query, strategy, **kwargs):
        calls.append(strategy)
        return original(query, strategy, **kwargs)

    monkeypatch.setattr(corpus, "retrieve", spy)
    for methods in [("bm25",), ("dense",), ("graph",), ("bm25", "dense"),
                    ("dense", "graph"), ("bm25", "graph"), ("bm25", "dense", "graph")]:
        calls.clear()
        result = retrieve_unified(corpus, "Motor Group Valley Mine connection",
                                  encoder=encoder, reranker=Ranker(), graph=graph,
                                  snapshot=3, methods=methods)
        diag = result["diagnostics"]
        assert calls == [m for m in methods if m != "graph"]
        assert diag["selected_methods"] == list(methods)
        assert diag["executed_methods"] == list(methods)
        assert (diag["graph"]["traversals"] > 0) == ("graph" in methods)
    calls.clear()
    result = retrieve_unified(corpus, "No matching entity", encoder=None, reranker=Ranker(),
                              graph=graph, snapshot=3, methods=("graph",))
    assert not calls and not result["hits"]
    assert result["diagnostics"]["graph"]["status"] == "no_matching_entity"


def test_adaptive_tool_requires_model_selection_and_distinguishes_combinations(tmp_path):
    corpus, encoder, graph = fixture(tmp_path)
    run = InvestigationRun(corpus, 3, graph=graph, retrieval_mode="adaptive")
    run.encoder = encoder
    run.reranker = Ranker()
    tools = {t.name: t for t in investigation_tools(run)}
    assert set(tools) == {"search_evidence", "read_evidence", "submit_report"}
    tool = tools["search_evidence"]
    query = "Motor Group Valley Mine connection"
    assert "Invalid arguments" in asyncio.run(tool.ainvoke({"query": query}))
    first = asyncio.run(tool.ainvoke({"query": query, "methods": ["bm25"]}))
    assert first["graph_status"] == "not_selected"
    second = asyncio.run(tool.ainvoke({"query": query, "methods": ["graph"]}))
    assert second["candidate_paths"]
    combined = asyncio.run(tool.ainvoke({"query": query, "methods": ["dense", "bm25"]}))
    assert combined["selected_methods"] == ["bm25", "dense"]
    assert asyncio.run(tool.ainvoke({"query": query, "methods": ["bm25", "dense"]}))["status"] == "repeated_query"
    assert asyncio.run(tool.ainvoke({"query": query, "methods": ["dense", "dense"]}))["status"] == "invalid_methods"
    assert [e["diagnostics"]["selected_methods"] for e in run.events if e["event"] == "search"] == [
        ["bm25"], ["graph"], ["bm25", "dense"]]
