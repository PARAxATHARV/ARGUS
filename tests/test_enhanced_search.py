import asyncio
from datetime import date

from argus.corpus import Corpus, bm25
from argus.investigator import InvestigationRun, investigation_tools
from argus.ranking import retrieve_strategies
from test_corpus import FixtureEncoder, entry


def population(tmp_path):
    corpus = Corpus(tmp_path / "corpus.sqlite3")
    encoder = FixtureEncoder()
    a = tmp_path / "release.html"
    a.write_text("<p>Graphite production report.</p>")
    b = tmp_path / "statistics.csv"
    b.write_text("year,material,production\n2024,graphite,8\n")
    c = tmp_path / "later.csv"
    c.write_text("year,material,production\n2025,graphite,12\n")
    for p, day in [(a, date(2024, 1, 1)), (b, date(2024, 2, 1)), (c, date(2025, 1, 1))]:
        corpus.ingest(entry(p, split="development", publication_date=day), encoder)
    return corpus, encoder


def test_scoped_retrieval_filters_before_ranking_and_honors_cutoff(tmp_path):
    corpus, encoder = population(tmp_path)
    for strategy in ("bm25", "dense"):
        hits = corpus.retrieve("graphite", strategy, encoder=encoder, snapshot=3,
                               as_of=date(2024, 12, 31), source_format="csv")["hits"]
        assert [h["document_id"] for h in hits] == ["statistics"]
        if strategy == "bm25":
            assert abs(hits[0]["score"] - bm25(1, 1, 1, 6, 6)) < 1e-8
        assert corpus.retrieve("graphite", strategy, encoder=encoder, snapshot=1,
                               source_format="csv")["hits"] == []
    fused = retrieve_strategies(corpus, "graphite", ("rrf",), encoder=encoder,
                                snapshot=3, as_of=date(2024, 12, 31), source_format="csv")[0]
    assert [h["document_id"] for h in fused["hits"]] == ["statistics"]


def test_hybrid_tool_is_optional_and_cites_original_source(tmp_path):
    corpus, encoder = population(tmp_path)
    baseline = InvestigationRun(corpus, 3)
    assert "search_hybrid" not in {t.name for t in investigation_tools(baseline)}
    run = InvestigationRun(corpus, 3, as_of=date(2024, 12, 31), enable_enhanced_search=True)
    run.__dict__["encoder"] = encoder
    tool = next(t for t in investigation_tools(run) if t.name == "search_hybrid")
    result = asyncio.run(tool.ainvoke({"query": "graphite", "source_format": "csv"}))
    assert result["status"] == "found"
    assert result["hits"][0]["format"] == "csv"
    reference = result["hits"][0]["reference"]
    hit = run.evidence[reference]
    text = corpus.inspect(hit["evidence_id"], snapshot=3, as_of=date(2024, 12, 31))["text"]
    assert hit["text"] == text[hit["span_start"]:hit["span_end"]]
    again = asyncio.run(tool.ainvoke({"query": "graphite", "source_format": "csv"}))
    assert again["status"] == "repeated_query"
    unscoped = asyncio.run(tool.ainvoke({"query": "graphite"}))
    assert unscoped["status"] == "found"
