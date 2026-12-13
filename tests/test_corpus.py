import asyncio
import math
import sqlite3
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from argus.corpus import Corpus, bm25
from argus.embeddings import Window
from argus.ingestion import DocumentInput, csv_spans, html_spans, manifest_entries, pdf_spans
from argus.investigator import DraftInput, InvestigationRun, investigation_tools
from argus.topics import topic_baseline
from argus.verifier import check_claims


class FixtureEncoder:
    key = "test-only"

    def __init__(self):
        self.calls = []

    def windows(self, text):
        return [Window(0, len(text), len(text.split()))]

    def encode(self, texts):
        self.calls.append(texts)
        return np.asarray(
            [[1, 0] if "graphite" in text.casefold() else [0, 1] for text in texts], dtype="<f4"
        )


def entry(path, document_id=None, **changes):
    return DocumentInput(
        **{
            "document_id": document_id or path.stem,
            "path": path,
            "format": path.suffix[1:],
            "title": path.stem,
            "issuer": "Fictional publisher",
            "source_url": f"https://fixtures.invalid/{path.name}",
            "publication_date": date(2026, 1, 1),
            "retrieved_date": date(2026, 12, 12),
            "license": "Synthetic test data",
            "access": "local_only",
            "split": "fixture",
            "source_family": path.stem,
            **changes,
        }
    )


def text_pdf() -> bytes:
    content = b"BT /F1 14 Tf 50 130 Td (Fictional graphite policy) Tj ET"
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(content), content),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    document = b"%PDF-1.4\n"
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(document))
        document += b"%d 0 obj\n%s\nendobj\n" % (number, body)
    start = len(document)
    document += b"xref\n0 6\n0000000000 65535 f \n"
    document += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    return document + b"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % start


def test_three_parsers_keep_anchors_and_csv_headers():
    assert pdf_spans(text_pdf())[0].anchor == "page:1"
    assert "Fictional graphite policy" == pdf_spans(text_pdf())[0].text
    html = html_spans(b"<main><nav>Menu</nav><h2>Scope</h2><p>Graphite.</p></main>", None)
    assert html[0].anchor == "section:1:Scope"
    assert html[0].text == "Scope\nGraphite."
    csv = csv_spans(b'id,material\nx,"graphite\nfeed"\ny,nickel\n', "id")
    assert [row.anchor for row in csv] == ["row:2:id=x", "row:4:id=y"]
    assert csv[1].text == "id: y\nmaterial: nickel"


def test_csv_rejects_mangled_records():
    with pytest.raises(ValueError, match="columns"):
        csv_spans(b"year,name\n2026,graphite,extra\n", None)
    with pytest.raises(ValueError, match="unique"):
        csv_spans(b"id,material\nx,nickel\nx,graphite\n", "id")


def test_pdf_crop_creates_a_new_version_and_preserves_old_citation(tmp_path):
    path = tmp_path / "policy.pdf"
    path.write_bytes(text_pdf())
    corpus = Corpus(tmp_path / "corpus.sqlite3")
    encoder = FixtureEncoder()
    corpus.ingest(entry(path), encoder)
    original = corpus.retrieve("graphite", "bm25")["hits"][0]
    selected = entry(path, pdf_regions={1: (45, 50, 165, 85)})
    corpus.ingest(selected, encoder)
    cropped = corpus.retrieve("graphite", "bm25")["hits"][0]
    assert cropped["anchor"] == "page:1:crop:45,50,165,85"
    assert "policy" not in cropped["text"]
    assert corpus.inspect(original["evidence_id"])["text"] == "Fictional graphite policy"
    assert corpus.ingest(selected, encoder)["status"] == "unchanged"
    with pytest.raises(ValueError, match="crop pages"):
        pdf_spans(text_pdf(), {0: (45, 50, 165, 85)})
    with pytest.raises(ValueError, match="contains no text"):
        pdf_spans(text_pdf(), {1: (45, 100, 165, 150)})


def test_incremental_retrieval_citations_and_snapshot(tmp_path):
    path = tmp_path / "policy.pdf"
    path.write_bytes(text_pdf())
    csv = tmp_path / "shipments.csv"
    csv.write_text("material,country\nnickel,Finland\n", encoding="utf-8")
    html = tmp_path / "report.html"
    html.write_text("<h1>Graphite</h1><p>Fictional supply note.</p>", encoding="utf-8")
    encoder = FixtureEncoder()
    corpus = Corpus(tmp_path / "corpus.sqlite3")
    original = corpus.ingest(entry(path), encoder)
    assert corpus.ingest(entry(path), encoder)["status"] == "unchanged"
    assert len(encoder.calls) == 1
    corpus.ingest(entry(html), encoder)
    corpus.ingest(entry(csv), encoder)
    initial = corpus.retrieve("graphite", "bm25", snapshot=original["snapshot"])
    hit = initial["hits"][0]
    assert hit["anchor"] == "page:1"
    assert corpus.inspect(hit["evidence_id"])["text"][hit["span_start"] : hit["span_end"]] == hit["text"]
    assert corpus.retrieve("nickel", "dense", encoder=encoder, top_k=1)["hits"][0]["anchor"] == "row:2"
    html.write_text("<h1>New version</h1><p>Fictional copper supply note.</p>", encoding="utf-8")
    corpus.ingest(entry(html), encoder)
    assert {hit["document_id"] for hit in corpus.retrieve("graphite", "bm25")["hits"]} == {"policy"}
    assert {hit["document_id"] for hit in corpus.retrieve("graphite", "bm25", snapshot=3)["hits"]} == {"policy", "report"}
    assert corpus.retrieve("nickel", "bm25", as_of=date(2025, 12, 31))["hits"] == []


def test_alias_provenance_near_duplicates_and_scope(tmp_path):
    source = tmp_path / "base.html"
    copy = tmp_path / "copy.html"
    text = "<p>" + " ".join(f"term{index}" for index in range(100)) + "</p>"
    source.write_text(text, encoding="utf-8")
    copy.write_text(text, encoding="utf-8")
    encoder = FixtureEncoder()
    corpus = Corpus(tmp_path / "corpus.sqlite3")
    corpus.ingest(entry(source), encoder)
    assert corpus.ingest(entry(copy), encoder)["canonical_document_id"] == "base"
    assert len(encoder.calls) == 1
    assert len(corpus.retrieve("term1", "bm25")["hits"]) == 1
    copy.write_text(text.replace("term35", "revised"), encoding="utf-8")
    result = corpus.ingest(entry(copy), encoder)
    assert result["status"] == "indexed"
    assert result["near_duplicates"][0]["document_id"] == "base"
    with pytest.raises(ValueError, match="separate databases"):
        corpus.ingest(entry(copy, split="development"), encoder)


def test_interrupted_publication_rolls_back(tmp_path, monkeypatch):
    source = tmp_path / "policy.html"
    source.write_text("<p>Graphite supply.</p>", encoding="utf-8")
    corpus = Corpus(tmp_path / "corpus.sqlite3")
    encoder = FixtureEncoder()
    original_publish = Corpus.publish_spans

    def interrupt(*args):
        original_publish(*args)
        raise RuntimeError("interrupted")

    with monkeypatch.context() as scoped:
        scoped.setattr(Corpus, "publish_spans", staticmethod(interrupt))
        with pytest.raises(RuntimeError, match="interrupted"):
            corpus.ingest(entry(source), encoder)
    assert corpus.retrieve("graphite", "bm25") == {"strategy": "bm25", "snapshot": 0, "hits": []}
    assert corpus.ingest(entry(source), encoder)["snapshot"] == 1


def test_parser_selection_change_gets_new_evidence_without_breaking_old_citation(tmp_path):
    source = tmp_path / "policy.html"
    source.write_text('<div id="a"><p>Graphite.</p></div><div id="b"><p>Nickel.</p></div>', encoding="utf-8")
    corpus = Corpus(tmp_path / "corpus.sqlite3")
    encoder = FixtureEncoder()
    corpus.ingest(entry(source, html_selector="#a"), encoder)
    old = corpus.retrieve("graphite", "bm25")["hits"][0]["evidence_id"]
    corpus.ingest(entry(source, html_selector="#b"), encoder)
    assert corpus.retrieve("graphite", "bm25")["hits"] == []
    assert corpus.inspect(old)["text"] == "Graphite."
    assert corpus.retrieve("nickel", "bm25")["hits"][0]["evidence_id"] != old


def test_html_exclusion_versions_the_selected_text(tmp_path):
    source = tmp_path / "release.html"
    source.write_text(
        '<main><p>Graphite.</p><div class="contact"><p>Contact details.</p></div></main>',
        encoding="utf-8",
    )
    corpus = Corpus(tmp_path / "corpus.sqlite3")
    encoder = FixtureEncoder()
    corpus.ingest(entry(source, html_selector="main"), encoder)
    original = corpus.retrieve("graphite", "bm25")["hits"][0]
    filtered = entry(source, html_selector="main", html_exclude_selector=".contact, .contact p")
    corpus.ingest(filtered, encoder)
    result = corpus.retrieve("graphite", "bm25")["hits"][0]
    assert result["text"] == "Graphite."
    assert result["evidence_id"] != original["evidence_id"]
    assert "Contact details." in corpus.inspect(original["evidence_id"])["text"]


def test_investigator_pins_read_only_evidence_and_attaches_only_seen_excerpts(tmp_path):
    source = tmp_path / "release.html"
    source.write_text("<main><p>Graphite for the first run.</p></main>", encoding="utf-8")
    path = tmp_path / "corpus.sqlite3"
    corpus = Corpus(path)
    encoder = FixtureEncoder()
    corpus.ingest(entry(source, split="development"), encoder)
    reader = Corpus(path, read_only=True)
    run = InvestigationRun(reader, reader.research_snapshot(None))
    source.write_text("<main><p>Graphite for the later run.</p></main>", encoding="utf-8")
    corpus.ingest(entry(source, split="development"), encoder)

    with reader.connection() as conn, pytest.raises(sqlite3.OperationalError, match="readonly"):
        conn.execute("DELETE FROM versions")

    async def verify_gate():
        search, _, read, submit = investigation_tools(run)
        assert "Invalid arguments" in await search.ainvoke({"query": " "})
        assert (await read.ainvoke({"reference": "E1"}))["status"] == "unseen_reference"
        draft = DraftInput(findings=[{"claim": "The first release names graphite.", "references": ["E1"]}], gaps=[])
        assert (await submit.ainvoke(draft.model_dump()))["status"] == "rejected"
        invalid = await submit.ainvoke({"findings": [{"claim": "Missing fact", "references": []}], "gaps": []})
        assert "findings.0.references" in invalid
        hits = await search.ainvoke({"query": "graphite"})
        assert hits["snapshot"] == 1
        assert hits["hits"][0]["text"] == "Graphite for the first run."
        assert (await search.ainvoke({"query": "  GRAPHITE  "}))["status"] == "repeated_query"
        excerpt = await read.ainvoke({"reference": "E1"})
        assert (await submit.ainvoke(draft.model_dump()))["status"] == "accepted_as_unverified_draft"
        assert run.report["status"] == "unverified_draft"
        assert run.report["citations"]["E1"]["evidence_id"] == excerpt["evidence_id"]
        assert run.report["citations"]["E1"]["text"] == excerpt["text"]

    asyncio.run(verify_gate())

    class Judge:
        def predict(self, premise, hypothesis):
            assert premise == "Graphite for the first run."
            assert hypothesis == "The first release names graphite."
            return "entailment"

    result = {"snapshot": 1, "report": run.report}
    assert check_claims(result, reader, Judge())[0]["status"] == "textual_support"
    assert run.report["status"] == "unverified_draft"
    with pytest.raises(ValueError, match="Unknown evidence ID"):
        check_claims({**result, "snapshot": 2}, reader, Judge())
    with pytest.raises(ValueError, match="Unknown evidence ID"):
        check_claims({**result, "as_of": "2025-12-31"}, reader, Judge())
    citation = run.report["citations"]["E1"]
    original_title = citation["title"]
    citation["title"] = "Misattributed release"
    with pytest.raises(ValueError, match="provenance"):
        check_claims(result, reader, Judge())
    citation["title"] = original_title
    run.report["citations"]["E1"]["text"] = "Altered citation."
    with pytest.raises(ValueError, match="differs from its stored source passage"):
        check_claims(result, reader, Judge())


@pytest.mark.parametrize("gaps", [[], ["The identity of the partner remains unresolved."]])
def test_submission_turn_retains_only_valid_cited_findings(tmp_path, gaps):
    from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
    from langchain_core.messages import AIMessage

    from argus.agent import Limits, build_bounded_agent, run_bounded_agent
    from argus.investigator import RECOVERY_GAP

    class ScriptedModel(FakeMessagesListChatModel):
        model: str = "test-only"

        def bind_tools(self, tools, **kwargs):
            return self

    source = tmp_path / "release.html"
    source.write_text("<main><p>Graphite.</p></main>", encoding="utf-8")
    path = tmp_path / "corpus.sqlite3"
    Corpus(path).ingest(entry(source, split="development"), FixtureEncoder())
    run = InvestigationRun(Corpus(path, read_only=True), 1, limits=Limits(model_calls=4))
    draft = {
        "findings": [
            {"claim": "The release names graphite.", "references": ["E1"]},
            {"claim": "Invented partner.", "references": []},
            {"claim": "Unseen supplier.", "references": ["E99"]},
        ],
        "gaps": gaps,
    }
    calls = [("search_lexical", {"query": "graphite"}), ("submit_report", draft),
             ("search_lexical", {"query": "late search"}), ("submit_report", draft)]
    model = ScriptedModel(responses=[
        AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"tool-{i}"}])
        for i, (name, args) in enumerate(calls)
    ])
    agent = build_bounded_agent(
        model, run, investigation_tools(run), policy="Find cited evidence.",
        submission_message="Submit cited findings or gaps.", reserve_submission=True,
        recover_submission=run.recover_submission,
    )
    reason = asyncio.run(run_bounded_agent(agent, run, {"messages": [("user", "Find the material and partner.")]}))
    assert reason == "draft_accepted"
    assert [item["event"] for item in run.events if item["event"] in {"tool_error", "tool_denied", "draft_recovered"}] == [
        "tool_error", "tool_denied", "draft_recovered",
    ]
    assert run.report["findings"] == draft["findings"][:1]
    assert run.report["gaps"] == (gaps or [RECOVERY_GAP])
    assert run.report["status"] == "unverified_draft"
    assert set(run.report["citations"]) == {"E1"}


def test_hand_calculated_bm25():
    assert bm25(1, 1, 2, 4, 4) == pytest.approx(math.log(2))
    assert bm25(0, 0, 0, 0, 0) == 0


def test_graph_paths_retain_direction_sources_and_snapshot_constraints(tmp_path):
    from argus.relation_extraction import Relation, candidates, ground_relation
    from argus.relationships import RelationshipIndex, alias_index, publish_graph

    files = {
        "deal": "<main><p>Graphite Works signed a supply agreement with Motor Group in 2024.</p></main>",
        "site": ("<main><p>GW jointly owns Valley Mine with Ridge Metals. "
                 "Valley Mine is located 40 kilometres south-west of Ridge Town.</p></main>"),
        "change": "<main><p>GW does not own Valley Mine.</p></main>",
    }
    path = tmp_path / "corpus.sqlite3"
    corpus = Corpus(path)
    for i, (name, html) in enumerate(files.items(), start=1):
        source = tmp_path / f"{name}.html"
        source.write_text(html, encoding="utf-8")
        corpus.ingest(entry(source, split="development", publication_date=date(2024, i, 1)), FixtureEncoder())
    aliases = [
        {"entity": "Graphite Works", "aliases": ["GW", "Shared"]},
        {"entity": "Ridge Metals", "aliases": ["Shared"]},
    ]
    metadata = {"aliases": aliases}
    windows = {item["document_id"]: item for item in candidates(corpus, 3, list(files), 1)}

    def ground(doc, subject, predicate, object_, time_text=""):
        return ground_relation(windows[doc], Relation(subject=subject, predicate=predicate, object=object_,
                               time_text=time_text), alias_index(aliases))

    deal = ground("deal", "Graphite Works", "supply_agreement", "Motor Group", time_text="2024")
    assert ground("deal", "Motor Group", "supply_agreement", "Graphite Works", time_text="2024") == deal
    assert ground("deal", "Graphite Works", "supply_agreement", "Motor Group", time_text="2025")["time_text"] == ""
    assert ground("site", "Unnamed Supplier", "owns", "Valley Mine") is None
    assert ground("site", "Valley Mine", "located_in", "Ridge Town") is None
    owned = ground("site", "GW", "owns", "Valley Mine")
    partner = ground("site", "Ridge Metals", "owns", "Valley Mine")
    negated = ground("change", "GW", "owns", "Valley Mine")
    first = publish_graph(corpus, 3, "first", metadata, [deal, owned, partner, negated], [])
    publish_graph(corpus, 3, "second", metadata, [deal], [])
    reader = Corpus(path, read_only=True)
    graph = RelationshipIndex.open(reader, 3, first)
    assert graph.search("Shared")["status"] == "ambiguous_entity"
    assert graph.search("Motor Group", target="Ridge Metals", depth=3, as_of=date(2024, 1, 31))["status"] == "unknown_entity"
    assert RelationshipIndex.open(reader, 3).search("Motor Group", target="Ridge Metals")["status"] == "unknown_entity"
    answer = graph.search("Motor Group", target="Ridge Metals", depth=3)
    assert answer["paths"][0]["entities"] == ["Motor Group", "Graphite Works", "Valley Mine", "Ridge Metals"]
    assert {path["steps"][1]["assertion"]["polarity"] for path in answer["paths"]} == {"affirmed", "negated"}
    assert [step["forward"] for step in answer["paths"][0]["steps"]] == [None, True, False]
    run = InvestigationRun(reader, 3, graph=graph)
    graph_hit = asyncio.run(run.search_relationships("Motor Group", "Ridge Metals"))
    for ref, citation in run.evidence.items():
        source_text = reader.inspect(citation["evidence_id"])["text"]
        assert citation["text"] == source_text[citation["span_start"]:citation["span_end"]]
        assert ref in graph_hit["evidence"]
    source.write_text("<main><p>New details on the mine.</p></main>", encoding="utf-8")
    corpus.ingest(entry(source, split="development", publication_date=date(2024, 4, 1)), FixtureEncoder())
    assert reader.research_snapshot(None) == 4
    assert RelationshipIndex.open(reader, 4) is None
    assert graph.search("Motor Group", target="Ridge Metals", depth=3) == answer


def test_agent_reranks_only_visible_references_without_changing_citations(tmp_path):
    source = tmp_path / "release.html"
    source.write_text("<main><p>Graphite.</p></main>", encoding="utf-8")
    path = tmp_path / "corpus.sqlite3"
    Corpus(path).ingest(entry(source, split="development"), FixtureEncoder())
    run = InvestigationRun(Corpus(path, read_only=True), 1, enable_reranker=True)

    class Judge:
        def scores(self, query, passages):
            assert query == "Which material?" and passages == ["Graphite."]
            return [1.0]

    run.reranker = Judge()
    tools = {item.name: item for item in investigation_tools(run)}

    async def verify_rerank():
        rejected = await tools["rerank_evidence"].ainvoke({"query": "Which material?", "references": ["E1"]})
        assert rejected["status"] == "unseen_reference"
        await tools["search_lexical"].ainvoke({"query": "graphite"})
        original = run.evidence["E1"].copy()
        result = await tools["rerank_evidence"].ainvoke({"query": "Which material?", "references": ["E1"]})
        assert result["hits"][0]["evidence_id"] == original["evidence_id"]
        assert run.evidence["E1"] == original

    asyncio.run(verify_rerank())


def test_manifest_paths_and_topic_baseline(tmp_path):
    records = []
    for number, (split, topic, text) in enumerate((
        ("training", "policy", "Tariff policy levies"),
        ("training", "sourcing", "Supplier graphite injection"),
        ("development", "policy", "Trade tariff customs policy"),
        ("development", "sourcing", "Graphite supplier commitment"),
    )):
        file = tmp_path / f"topic-{number}.html"
        file.write_text(f"<p>{text}</p>", encoding="utf-8")
        records.append(entry(file, split=split, topic=topic))
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(records[0].model_copy(update={"path": Path("topic-0.html")}).model_dump_json(), encoding="utf-8")
    assert manifest_entries(manifest)[0].path == records[0].path
    result = topic_baseline(records[:2], records[2:])
    assert result["metrics"]["accuracy"] == 1.0
    with pytest.raises(ValueError, match="families"):
        topic_baseline(records[:2], [records[2].model_copy(update={"source_family": records[0].source_family})])
