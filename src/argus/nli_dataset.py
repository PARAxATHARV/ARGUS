"""Evidence-claim annotation export and split validation for domain NLI."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from argus.corpus import ACTIVE, CANDIDATES, Corpus
from argus.context_verification import contextual_premise, source_for
from argus.verifier import LABELS

SPLITS = ("train", "dev", "test")
# These are supervised NLI splits, NOT previously unseen project sources.
FAMILIES = {
    "train": ["bmw-livent-fenix", "bmw-ganfeng-australia", "eu-battery-due-diligence",
              "mcs-2025-lithium", "bmw-cobalt-due-diligence", "bmw-gen6-cell-sourcing",
              "bmw-battery-circularity", "eu-critical-raw-materials-act"],
    "dev": ["bmw-rio-tinto-aluminium", "eu-cbam"],
    "test": ["bmw-ega-aluminium", "bmw-salzgitter-steel"],
}


def normalized(text):
    return " ".join(text.casefold().split())


def export_queue(corpus, snapshot, windows_per_family=4):
    if not 1 <= windows_per_family <= 20:
        raise ValueError("windows-per-family must be 1–20")
    pinned = corpus.research_snapshot(snapshot)
    families = {family: split for split, names in FAMILIES.items() for family in names}
    grouped = defaultdict(list)
    with corpus.connection() as conn:
        for row in conn.execute(ACTIVE + CANDIDATES + " ORDER BY v.document_id, c.start_char, c.chunk_id",
                                (pinned, None, None)):
            meta = json.loads(row["metadata"])
            family = meta["source_family"]
            if family not in families:
                raise ValueError(f"Unassigned source family: {family}")
            grouped[family].append((dict(row), meta))
    if set(grouped) != set(families):
        raise ValueError("Queue requires all configured source families")
    records = []
    for family, windows in sorted(grouped.items()):
        # Spread selections across the family's ordered windows. This is a
        # review queue, not a random or representative evaluation sample.
        count = min(len(windows), windows_per_family)
        positions = [i * len(windows) // count for i in range(count)]
        for position in positions:
            row, meta = windows[position]
            citation = {"evidence_id": row["evidence_id"], "document_id": row["document_id"],
                        "sha256": row["sha256"], "anchor": row["anchor"],
                        "span_start": row["start_char"], "span_end": row["end_char"],
                        "text": row["excerpt"], "title": meta["title"],
                        "publication_date": meta["publication_date"], "source_url": meta["source_url"]}
            for slot in range(1, 4):
                records.append({"id": f"{row['chunk_id']}-{slot}", "split": families[family],
                                "source_family": family, "snapshot": pinned, "citation": citation,
                                "premise": contextual_premise(citation, title=True),
                                "hypothesis": "", "label": None, "author": "", "reviewer": "",
                                "review_status": "pending", "review_note": "",
                                "origin": "corpus_reviewed"})
    return records


def load_dataset(path, *, smoke=False, corpus=None):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    groups = {split: [] for split in SPLITS}
    owners = {}
    seen_ids = set()
    seen_pairs = set()
    for row in rows:
        split = row["split"]
        if split not in groups or row["id"] in seen_ids:
            raise ValueError("Invalid split or duplicate example ID")
        seen_ids.add(row["id"])
        for field in ("premise", "hypothesis", "source_family"):
            if not isinstance(row[field], str) or not row[field].strip():
                raise ValueError(f"Missing {field} in {row['id']}")
        if row["label"] not in LABELS.values():
            raise ValueError(f"Invalid or missing NLI label in {row['id']}")
        keys = [("family", row["source_family"]), ("premise", normalized(row["premise"]))]
        pair = (normalized(row["premise"]), normalized(row["hypothesis"]))
        if pair in seen_pairs:
            raise ValueError("Duplicate premise/hypothesis pair")
        seen_pairs.add(pair)
        if smoke:
            if row["origin"] != "fictional_smoke":
                raise ValueError("Smoke mode requires explicitly fictional fixtures")
        else:
            if (row["origin"] != "corpus_reviewed" or row["review_status"] != "approved"
                    or not row["author"].strip() or not row["reviewer"].strip()
                    or normalized(row["author"]) == normalized(row["reviewer"])
                    or not row["review_note"].strip()):
                raise ValueError(f"Independent documented review required: {row['id']}")
            if corpus is None or type(row["snapshot"]) is not int:
                raise ValueError("A pinned local corpus is required")
            source = source_for(corpus, row["citation"], corpus.research_snapshot(row["snapshot"]), None)
            if source["metadata"]["source_family"] != row["source_family"]:
                raise ValueError("Source family differs from canonical provenance")
            if row["source_family"] not in FAMILIES[split]:
                raise ValueError("Source family outside declared split")
            if row["premise"] != contextual_premise(row["citation"], title=True):
                raise ValueError("Premise differs from canonical citation representation")
            keys.append(("raw_source", row["citation"]["sha256"]))
            keys.append(("source_text", normalized(row["citation"]["text"])))
        for key in keys:
            if owners.setdefault(key, split) != split:
                raise ValueError("Cross-split source or premise leakage")
        groups[split].append(row)
    for split, examples in groups.items():
        if {row["label"] for row in examples} != set(LABELS.values()):
            raise ValueError(f"{split} must contain all three NLI labels")
    if not smoke and len({row["snapshot"] for row in rows}) != 1:
        raise ValueError("All reviewed pairs must use one pinned snapshot")
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("artifacts/bmw-development/corpus.sqlite3"))
    parser.add_argument("--snapshot", type=int, required=True)
    parser.add_argument("--windows-per-family", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = export_queue(Corpus(args.db, read_only=True), args.snapshot, args.windows_per_family)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"output": str(args.output), "snapshot": args.snapshot,
                      "pending_rows": len(rows),
                      "by_split": {s: sum(r["split"] == s for r in rows) for s in SPLITS},
                      "status": "unlabeled_review_queue_not_training_data"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
