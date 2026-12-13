import asyncio
from datetime import date

from argus.investigator import InvestigationRun, investigation_tools
from argus.unified_retrieval import retrieve_unified
from test_unified_retrieval import fixture, Ranker


def test_document_scope_before_ranking_and_graph_path_filter(tmp_path):
    corpus, encoder, graph = fixture(tmp_path)
    for methods in (("bm25",), ("dense",), ("graph",), ("bm25", "dense", "graph")):
        result = retrieve_unified(corpus, "Motor Group Valley Mine connection", encoder=encoder,
                                  reranker=Ranker(), graph=graph, snapshot=3, methods=methods,
                                  document_id="mine")
        assert result["diagnostics"]["document_scope"] == "mine"
        assert all(hit["document_id"] == "mine" for hit in result["hits"])
        if methods == ("dense",):
            assert result["diagnostics"]["dense_candidates"] == 1
        assert not any(len(p["chunks"]) > 1 for p in result["diagnostics"]["graph"]["returned_paths"])
    result = retrieve_unified(corpus, "Valley Mine", encoder=encoder, reranker=Ranker(),
                              snapshot=3, as_of=date(2024, 12, 31), methods=("bm25", "dense"),
                              document_id="later")
    assert result["hits"] == []


def test_followup_requires_seen_reference_and_preserves_agent_selection(tmp_path):
    corpus, encoder, graph = fixture(tmp_path)
    run = InvestigationRun(corpus, 3, graph=graph, retrieval_mode="adaptive",
                           enable_source_followup=True)
    run.encoder = encoder
    run.reranker = Ranker()
    tools = {t.name: t for t in investigation_tools(run)}
    assert "search_source" in tools
    query = "Graphite Works"
    call = tools["search_source"]
    assert asyncio.run(call.ainvoke({"reference": "E1", "query": query,
                                     "methods": ["bm25"]}))["status"] == "unseen_reference"
    initial = asyncio.run(tools["search_evidence"].ainvoke({"query": query, "methods": ["bm25"]}))
    hit = initial["hits"][0]
    follow = asyncio.run(call.ainvoke({"reference": hit["reference"], "query": query,
                                     "methods": ["bm25"]}))
    assert follow["status"] == "found"
    assert follow["selected_methods"] == ["bm25"]
    assert all(h["document_id"] == hit["document_id"] for h in follow["hits"])
    assert run.events[-1]["document_scope"] == hit["document_id"]
    assert asyncio.run(call.ainvoke({"reference": hit["reference"], "query": query,
                                     "methods": ["bm25"]}))["status"] == "repeated_query"
    run.enable_source_followup = False
    assert "search_source" not in {t.name for t in investigation_tools(run)}
