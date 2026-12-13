import asyncio
from types import SimpleNamespace

import argus.full_graph as module
from argus.corpus import Corpus
from argus.relationships import RelationshipIndex
from test_corpus import FixtureEncoder, entry


def test_full_graph_resume_reuse_and_snapshot_revision(tmp_path, monkeypatch):
    first = tmp_path / "first.html"
    second = tmp_path / "second.html"
    first.write_text("<p>Graphite Works owns Valley Mine.</p>")
    second.write_text("<p>Nickel Works owns Ridge Mine.</p>")
    corpus = Corpus(tmp_path / "corpus.sqlite3")
    encoder = FixtureEncoder()
    for path in (first, second):
        corpus.ingest(entry(path, split="development"), encoder)
    calls = []

    class NER:
        def __init__(self, cache):
            pass

        def mentions(self, text):
            name = text.split()[0]
            return [{"text": name, "start": 0, "end": len(name), "label": "ORG"}]

    class Model:
        async def ainvoke(self, messages):
            calls.append(messages)
            return SimpleNamespace(content='{"relations":[]}')

    monkeypatch.setattr(module, "DistilBertNER", NER)
    monkeypatch.setattr(module, "local_model", lambda *a, **k: Model())

    def build(snapshot, limit=None, digest="fixture"):
        return asyncio.run(module.build_full_graph(corpus, snapshot, [], tmp_path, "fixture", digest,
                                                    max_new_windows=limit))

    partial = build(2, 1)
    assert partial["status"] == "partial_cache_only"
    assert partial["generation"] is None
    assert RelationshipIndex.open(corpus, 2) is None
    done = build(2, 1)
    assert done["status"] == "indexed"
    assert done["completed_windows"] == 2
    assert done["reused_windows"] == done["new_windows"] == 1
    assert len(calls) == 2
    assert build(2)["status"] == "unchanged"
    assert len(calls) == 2
    original = RelationshipIndex.open(corpus, 2, done["generation"])
    assert original.mentions("first")[0]["text"] == "Graphite"

    first.write_text("<p>Copper Works owns Valley Mine.</p>")
    corpus.ingest(entry(first, split="development"), encoder)
    revised = build(3)
    assert revised["reused_windows"] == revised["new_windows"] == 1
    assert len(calls) == 3
    assert RelationshipIndex.open(corpus, 3).mentions("first")[0]["text"] == "Copper"
    assert original.mentions("first")[0]["text"] == "Graphite"
    assert build(3, digest="changed")["new_windows"] == 2
    assert len(calls) == 5
