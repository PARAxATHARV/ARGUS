from argus.corpus import Corpus
from argus.topics import fit_topic_classifier
from argus.topic_pilot import backfill
from test_corpus import FixtureEncoder, entry


def test_learned_topics_ingest_and_backfill_without_reembedding(tmp_path):
    policy = tmp_path / "policy.html"
    supplier = tmp_path / "supplier.html"
    policy.write_text("<p>tariff regulation policy customs duties</p>")
    supplier.write_text("<p>supplier contract agreement lithium sourcing</p>")
    train = [entry(policy, split="training", topic="policy"),
             entry(supplier, split="training", topic="supplier")]
    classifier = fit_topic_classifier(train)
    assert classifier.predict("tariff regulation policy")["topic"] == "policy"
    assert classifier.predict("supplier agreement lithium")["topic"] == "supplier"
    path = tmp_path / "new.html"
    path.write_text("<p>supplier agreement lithium</p>")
    corpus = Corpus(tmp_path / "corpus.sqlite3")
    encoder = FixtureEncoder()
    document = entry(path, split="development")
    initial = corpus.ingest(document, encoder)
    rows = backfill(corpus, initial["snapshot"], classifier)
    assert rows[0]["topic"] == "supplier"
    assert corpus.ingest(document, encoder, topic_classifier=classifier)["status"] == "unchanged"
    assert len(encoder.calls) == 1
    path.write_text("<p>tariff regulation policy</p>")
    newer = corpus.ingest(document, encoder, topic_classifier=classifier)
    assert newer["snapshot"] == 2
    with corpus.connection() as connection:
        records = connection.execute("SELECT version, prediction FROM topic_predictions ORDER BY version").fetchall()
    import json
    assert [json.loads(row["prediction"])["topic"] for row in records] == ["supplier", "policy"]
    assert corpus.research_snapshot(None) == 2
    assert len(encoder.calls) == 2
