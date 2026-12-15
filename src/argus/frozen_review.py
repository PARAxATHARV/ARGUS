"""Local-only reviewed BMW question bank validation. No answer generation."""
import argparse
import hashlib
import json
from datetime import date
from pathlib import Path

from argus.corpus import Corpus
from argus.retrieval_eval import load_checks, normalized
from argus.verifier import source_for

CATEGORIES = ("exact", "semantic", "multi_hop", "context", "temporal", "abstention")


def validate(rows, corpus, snapshot, development, *, minimum=50):
    if len(rows) < minimum:
        raise ValueError(f"Need at least {minimum} distinct reviewed questions")
    ids, questions = set(), set()
    for row in rows:
        key, question = row["id"], normalized(row["question"])
        if not key.strip() or not question or key in ids or question in questions or question in development:
            raise ValueError("Duplicate or known development question")
        ids.add(key)
        questions.add(question)
        if row["category"] not in CATEGORIES or row["answerability"] not in ("answerable", "partial", "unanswerable"):
            raise ValueError("Invalid category or answerability")
        if (row["review_status"] != "approved" or not row["author"].strip()
                or not row["reviewer"].strip() or normalized(row["author"]) == normalized(row["reviewer"])
                or normalized(row["reviewer"]).startswith("ai:") or not row["review_note"].strip()):
            raise ValueError("Independent documented human review required")
        day = date.fromisoformat(row["as_of"]) if row["as_of"] else None
        claims, gaps = row["claims"], row["gaps"]
        if not isinstance(claims, list) or not isinstance(gaps, list) or not isinstance(row["conflicts"], list):
            raise ValueError("Expected lists of atomic claims, gaps and conflicts")
        if row["answerability"] == "answerable" and not claims:
            raise ValueError("Answerable question needs reference claims")
        if row["answerability"] != "answerable" and not gaps:
            raise ValueError("Missing or partial answer needs explicit gaps")
        if row["answerability"] == "unanswerable" and claims:
            raise ValueError("Use partial for a question with supported answer components")
        for claim in claims:
            if not claim["claim"].strip() or not claim["evidence_sets"]:
                raise ValueError("Each claim requires alternative sufficient evidence sets")
            for alternative in claim["evidence_sets"]:
                if not alternative:
                    raise ValueError("Empty evidence set")
                for citation in alternative:
                    source_for(corpus, citation, snapshot, day)
    return {"count": len(rows), "categories": {c: sum(r["category"] == c for r in rows) for c in CATEGORIES},
            "answerability": {a: sum(r["answerability"] == a for r in rows)
                              for a in ("answerable", "partial", "unanswerable")}}


def load_reviewed(path, corpus, snapshot, *, development_only=False):
    raw = path.read_bytes()
    rows = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    development = set() if development_only else {
        normalized(c.question) for name in ("development-retrieval-checks.jsonl", "investigation-model-development.jsonl")
        for c in load_checks(Path("data") / name)
    }
    if not development_only:
        fresh = json.loads(Path("data/fresh-development-questions.json").read_text(encoding="utf-8"))
        development.update(normalized(case["question"]) for case in fresh)
    summary = validate(rows, corpus, snapshot, development, minimum=1 if development_only else 50)
    return rows, {"gold_sha256": hashlib.sha256(raw).hexdigest(), **summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reviewed", type=Path, required=True)
    parser.add_argument("--snapshot", type=int, required=True)
    parser.add_argument("--db", type=Path, default=Path("artifacts/bmw-development/corpus.sqlite3"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Choose a fresh manifest path")
    corpus = Corpus(args.db, read_only=True)
    snapshot = corpus.research_snapshot(args.snapshot)
    _, summary = load_reviewed(args.reviewed, corpus, snapshot)
    report = {"status": "review_metadata_and_citations_validated_not_semantic_certification",
              "snapshot": snapshot, **summary,
              "limitations": ["Human independence, semantic distinctness, evidence completeness and relevance must be reviewed manually.",
                              "Exact duplicate check does not detect paraphrases.",
                              "Source-family separation and configuration lock require separate documented audit."]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
