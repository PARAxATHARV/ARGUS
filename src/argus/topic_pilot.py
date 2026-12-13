"""Exploratory topic pilot and derived SQLite prediction backfill."""
import argparse
import json
from pathlib import Path

from argus.corpus import ACTIVE, Corpus
from argus.ingestion import manifest_entries
from argus.topics import assess_topic_classifier, fit_topic_classifier


def backfill(corpus, snapshot, classifier):
    pinned = corpus.research_snapshot(snapshot)
    with corpus.connection() as conn:
        conn.execute("BEGIN")
        rows = list(conn.execute(
            ACTIVE + "SELECT v.snapshot, v.document_id, COALESCE(v.duplicate_of,v.snapshot) AS canonical "
            "FROM versions v JOIN active a USING(snapshot) ORDER BY v.document_id",
            (pinned, None, None)))
        prepared = []
        for row in rows:
            text = "\n".join(s["text"] for s in conn.execute(
                "SELECT text FROM spans WHERE version=? ORDER BY rowid", (row["canonical"],)))
            if not text:
                raise ValueError(f"No stored text for {row['document_id']}")
            prepared.append((row["snapshot"], row["document_id"], classifier.predict(text)))
    with corpus.connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        for version, _, prediction in prepared:
            corpus.store_topic(conn, version, prediction)
    return [{"version": v, "document_id": d, **p} for v, d, p in prepared]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.bmw-development.jsonl"))
    parser.add_argument("--labels", type=Path, default=Path("data/topic-development-labels.json"))
    parser.add_argument("--db", type=Path, default=Path("artifacts/bmw-development/corpus.sqlite3"))
    parser.add_argument("--snapshot", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(args.labels.read_text())
    entries = manifest_entries(args.manifest)
    if set(spec["labels"]) != {e.document_id for e in entries}:
        raise ValueError("Topic labels must cover the selected manifest exactly")
    if any(e.split not in {"development", "training"} for e in entries):
        raise ValueError("Pilot only accepts development/training sources")
    dev_families = set(spec["development_families"])
    train, dev = [], []
    for entry in entries:
        split = "development" if entry.source_family in dev_families else "training"
        record = entry.model_copy(update={"split": split, "topic": spec["labels"][entry.document_id],
                                          "path": entry.path.resolve()})
        (dev if split == "development" else train).append(record)
    if not train or not dev:
        raise ValueError("Training and development must both be populated")
    classifier = fit_topic_classifier(train)
    assessment = assess_topic_classifier(classifier, train, dev)
    if not args.db.is_file():
        raise ValueError("Existing corpus required")
    args.output.mkdir(parents=True, exist_ok=False)
    corpus = Corpus(args.db)
    predictions = backfill(corpus, args.snapshot, classifier)
    training = args.output / "train.jsonl"
    training.write_text("\n".join(e.model_dump_json() for e in train) + "\n")
    (args.output / "dev.jsonl").write_text("\n".join(e.model_dump_json() for e in dev) + "\n")
    report = {"label_status": spec["status"], "snapshot": args.snapshot,
              "model_key": classifier.key, "training_families": sorted({e.source_family for e in train}),
              "development_families": sorted(dev_families), "assessment": assessment,
              "indexed_predictions": predictions, "training_manifest": str(training)}
    (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "indexed_predictions"}
                     | {"indexed_documents": len(predictions)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
