"""Development-only contextual NLI and independent retrieval comparison.

No claim is published or promoted. The date describes source publication,
not necessarily the event; titles are source statements, not trusted facts.
"""
import argparse
import json
from datetime import date
from pathlib import Path
from time import perf_counter

from argus.claim_ledger import build_ledger, digest, read_accepted_trace, write_ledger
from argus.corpus import Corpus
from argus.verifier import DebertaNLI, MODEL_ID, MODEL_REVISION

LABELS = {"entailment", "neutral", "contradiction", "input_too_long"}


def predict(judge, premise, claim):
    started = perf_counter()
    label = judge.predict(premise, claim)
    label = "input_too_long" if label is None else label
    if label not in LABELS:
        raise ValueError("Unexpected NLI label")
    return {"label": label, "elapsed_ms": (perf_counter() - started) * 1000}


def contextual_premise(citation, *, title=False, text=None):
    parts = ["Source publication date (not necessarily the event date): " + citation["publication_date"]]
    if title:
        parts.append("Source title (reported by the source): " + citation["title"])
    parts.append("Source text:\n" + (citation["text"] if text is None else text))
    return "\n".join(parts)


def source_for(corpus, citation, snapshot, as_of):
    source = corpus.inspect(citation["evidence_id"], snapshot=snapshot, as_of=as_of)
    start, end = citation["span_start"], citation["span_end"]
    if (type(start) is not int or type(end) is not int or not 0 <= start < end <= len(source["text"])
            or citation["text"] != source["text"][start:end]
            or citation["sha256"] != source["sha256"]):
        raise ValueError("Candidate differs from the pinned source")
    for field in ("document_id", "anchor"):
        if citation[field] != source[field]:
            raise ValueError("Candidate provenance mismatch")
    for field in ("publication_date", "title", "source_url"):
        if citation[field] != source["metadata"][field]:
            raise ValueError("Candidate metadata mismatch")
    return source


def passage_key(citation):
    return citation["evidence_id"], citation["span_start"], citation["span_end"]


def compare_context(result, corpus, judge, *, trace_sha256, verifier, top_k=8):
    if not 1 <= top_k <= 20:
        raise ValueError("top-k must be between 1 and 20")
    started = perf_counter()
    baseline = build_ledger(result, corpus, judge, trace_sha256=trace_sha256, verifier=verifier)
    snapshot = baseline["snapshot"]
    cutoff = date.fromisoformat(baseline["as_of"]) if baseline["as_of"] else None
    records = []
    for record in baseline["claims"]:
        claim = record["claim"]
        cited = []
        families = set()
        keys = set()
        for passage in record["passages"]:
            ref = passage["reference"]
            citation = baseline["evidence"][ref]
            source = source_for(corpus, citation, snapshot, cutoff)
            families.add(source["metadata"]["source_family"])
            keys.add(passage_key(citation))
            cited.append({
                "reference": ref, "document_id": citation["document_id"],
                "source_family": source["metadata"]["source_family"],
                "passage_only": passage["label"],
                "passage_plus_publication_date": predict(judge, contextual_premise(citation), claim),
                "passage_plus_date_and_title": predict(judge, contextual_premise(citation, title=True), claim),
                "full_source_span_plus_date": predict(judge, contextual_premise(citation, text=source["text"]), claim),
                "full_source_span_chars": len(source["text"]),
            })
        # A separate bounded search uses the proposition, not the investigator's
        # chosen references. It does not guarantee counterevidence recall.
        hits = corpus.retrieve(claim, "bm25", snapshot=snapshot, as_of=cutoff, top_k=top_k)["hits"]
        additional = []
        for hit in hits:
            if passage_key(hit) in keys:
                continue
            keys.add(passage_key(hit))
            source = source_for(corpus, hit, snapshot, cutoff)
            family = source["metadata"]["source_family"]
            additional.append({
                "citation": hit, "source_family": family,
                "same_family_as_citation": family in families,
                "passage_only": predict(judge, hit["text"], claim),
                "passage_plus_date_and_title": predict(judge, contextual_premise(hit, title=True), claim),
                "status": "retrieved_candidate_not_verified",
            })
        records.append({
            "claim_id": record["claim_id"], "claim": claim,
            "baseline_assessment": record["assessment"], "cited": cited,
            "additional_candidates": additional,
            "retrieval_returned_windows": len(hits),
            "publication_status": "withheld_pending_contextual_verification",
        })
    payload = {
        "schema": "argus-context-comparison-v1", "run_id": baseline["run_id"], "snapshot": snapshot,
        "as_of": baseline["as_of"], "trace_sha256": trace_sha256,
        "baseline_ledger_sha256": baseline["ledger_sha256"], "verifier": verifier,
        "status": "development_diagnostic_not_verified_report",
        "retrieval": {"strategy": "bm25", "top_k": top_k, "query": "original claim"},
        "claims": records, "elapsed_seconds": perf_counter() - started,
        "limitations": [
            "Metadata dates are publication dates, not event dates; source titles may contain reported assertions.",
            "NLI predictions do not establish contextual alignment, truth or publication eligibility.",
            "Long inputs are unassessed; no silent truncation.",
            "Separate retrieval is bounded and does not guarantee counterevidence recall or independent sources.",
            "Different source families are not proof of reporting independence.",
        ],
    }
    return {**payload, "comparison_sha256": digest(payload)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("artifacts/bmw-development/corpus.sqlite3"))
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--model-cache", type=Path, default=Path("artifacts/models"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=8)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Choose a new comparison output path")
    draft, sha = read_accepted_trace(args.trace)
    report = compare_context(draft, Corpus(args.db, read_only=True), DebertaNLI(args.model_cache),
                             trace_sha256=sha, verifier={"model": MODEL_ID, "revision": MODEL_REVISION},
                             top_k=args.top_k)
    write_ledger(report, args.output)
    print(json.dumps({
        "output": str(args.output), "snapshot": report["snapshot"], "run_id": report["run_id"],
        "status": report["status"], "elapsed_seconds": report["elapsed_seconds"],
        "claims": [{
            "claim": item["claim"], "baseline_assessment": item["baseline_assessment"],
            "cited": item["cited"], "publication_status": item["publication_status"],
            "additional_candidates": [{
                "document_id": candidate["citation"]["document_id"],
                "evidence_id": candidate["citation"]["evidence_id"],
                "rank": candidate["citation"]["rank"],
                "same_family_as_citation": candidate["same_family_as_citation"],
                "passage_only": candidate["passage_only"]["label"],
                "passage_plus_date_and_title": candidate["passage_plus_date_and_title"]["label"],
            } for candidate in item["additional_candidates"]],
        } for item in report["claims"]],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
