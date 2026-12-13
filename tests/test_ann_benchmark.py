"""Fictional vectors and corpus checks; no downloads or model required."""
from datetime import date

import numpy as np
import pytest

from argus.ann_benchmark import LocalHNSW, Population, exact_neighbors, load_population, neighbor_recall
from argus.corpus import Corpus
from test_corpus import FixtureEncoder, entry


def population(ids, vectors):
    return Population(ids, np.asarray(vectors, dtype="<f4"), {}, "fixture")


def test_exact_order_and_recall():
    pop = population(["a", "b", "c"], [[1, 0], [1, 0], [0, 1]])
    assert exact_neighbors(pop, np.array([1, 0]), 2) == ["a", "b"]
    assert neighbor_recall(["a", "b"], ["b", "c"]) == 0.5
    assert neighbor_recall([], []) is None


def test_population_uses_same_snapshot_cutoff_and_vectors(tmp_path):
    path = tmp_path / "policy.html"
    corpus = Corpus(tmp_path / "corpus.sqlite3")
    encoder = FixtureEncoder()
    path.write_text("<h1>Graphite</h1><p>Old source.</p>")
    corpus.ingest(entry(path, publication_date=date(2025, 1, 1)), encoder)
    path.write_text("<h1>Nickel</h1><p>Revised source.</p>")
    corpus.ingest(entry(path, publication_date=date(2026, 1, 1)), encoder)
    old = load_population(corpus, encoder, 1)
    filtered = load_population(corpus, encoder, 2, date(2025, 12, 31))
    new = load_population(corpus, encoder, 2)
    assert old.ids == filtered.ids
    assert old.fingerprint == filtered.fingerprint
    assert not set(old.ids) & set(new.ids)
    assert len(encoder.calls) == 2  # Population load did not re-embed.
    query = np.asarray([1, 0], dtype="<f4")
    assert exact_neighbors(filtered, query, 5) == [
        hit["chunk_id"] for hit in corpus.retrieve(
            "graphite", "dense", encoder=encoder, snapshot=2, as_of=date(2025, 12, 31))["hits"]]
    assert load_population(corpus, encoder, 2, date(2024, 1, 1)).ids == []


def test_real_chroma_membership_search_and_update(tmp_path):
    pytest.importorskip("chromadb", reason="Install optional ann group to exercise actual HNSW")
    # Distinct unit vectors and enough inserts to exceed the configured sync threshold.
    angles = np.linspace(0, 1.5, 16)
    vectors = np.stack([np.cos(angles), np.sin(angles)], axis=1).astype("<f4")
    old = population([f"id-{i:02}" for i in range(15)], vectors[:15])
    new = population([f"id-{i:02}" for i in range(1, 16)], vectors[1:])
    index = LocalHNSW(tmp_path / "ann")
    index.add(old, set(old.ids))
    index.check_membership(old)
    query = vectors[0]
    assert index.query(query, 3, set(old.ids))[0] == "id-00"
    assert index.update(old, new) == {"added": 1, "removed": 1, "unchanged": 14}
    index.check_membership(new)
    hits = index.query(query, 3, set(new.ids))
    assert hits[0] == "id-01"
    assert "id-00" not in hits
    assert index.query(query, 3, set()) == []
