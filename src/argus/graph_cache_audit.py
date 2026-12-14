"""Read-only, cache-only audit of relation extraction across source documents."""
import argparse
import json
from collections import Counter
from pathlib import Path

from argus.corpus import Corpus
from argus.full_graph import active_windows, cache_lookup


def summarize_cached(windows, lookup):
    documents = {}
    records = []
    for window in windows:
        doc = window["document_id"]
        row = documents.setdefault(doc, {"windows": 0, "cached": 0, "zero_proposal_windows": 0,
                                         "proposed": 0, "rejected": 0, "accepted_proposals": 0,
                                         "mentions": 0, "reason_counts": Counter(),
                                         "missing_original_diagnostics": 0})
        row["windows"] += 1
        cached = lookup(window["chunk_id"])
        if cached is None:
            continue
        row["cached"] += 1
        row["proposed"] += cached["proposed"]
        row["rejected"] += cached["rejected"]
        row["accepted_proposals"] += len(cached["edges"])
        row["mentions"] += len(cached["mentions"])
        row["zero_proposal_windows"] += int(cached["proposed"] == 0)
        diagnostics = cached.get("proposal_diagnostics")
        if diagnostics is None:
            row["missing_original_diagnostics"] += 1
        else:
            row["reason_counts"].update(p["reason"] for p in diagnostics)
        if cached["proposed"]:
            records.append({**{k: window[k] for k in ("document_id", "chunk_id", "evidence_id", "anchor", "start_char", "excerpt")},
                            "proposed": cached["proposed"], "rejected": cached["rejected"],
                            "original_proposal_diagnostics": diagnostics, "accepted_edges": cached["edges"]})
    return {"documents": documents, "proposal_records": records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("artifacts/bmw-development/corpus.sqlite3"))
    parser.add_argument("--snapshot", type=int, required=True)
    parser.add_argument("--config-key", required=True, help="Exact published extraction configuration key")
    parser.add_argument("--catalog", type=Path, default=Path("data/fresh-development-sources.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Choose a new audit output path")
    ids = {r["document_id"] for r in json.loads(args.catalog.read_text())}
    corpus = Corpus(args.db, read_only=True)
    windows = [w for w in active_windows(corpus, args.snapshot) if w["document_id"] in ids]
    if {w["document_id"] for w in windows} != ids:
        raise ValueError("Catalog documents missing from requested snapshot")
    audit = summarize_cached(windows, lambda key: cache_lookup(corpus, args.config_key, key))
    if any(r["cached"] != r["windows"] for r in audit["documents"].values()):
        raise ValueError("Incomplete cache for this snapshot/configuration; audit not published")
    report = {"snapshot": args.snapshot, "config_key": args.config_key,
              "note": "Original cached proposals only; per-window mention and accepted counts may contain duplicates. Zero proposals is not a measured false negative without reviewed gold.",
              **audit}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)
        file.write("\n")
    print(json.dumps({k: v for k, v in report.items() if k != "proposal_records"} |
                     {"output": str(args.output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
