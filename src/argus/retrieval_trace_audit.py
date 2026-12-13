"""Read-only diagnosis of adaptive investigation traces, including failed runs."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

from argus.claim_ledger import digest
from argus.corpus import Corpus
from argus.context_verification import source_for
from argus.retrieval_eval import evidence_group_ranks, load_checks


def audit_trace(events, check, corpus, *, include_passages=False):
    if (len(events) < 2 or not all(isinstance(e, dict) for e in events)
            or events[0].get("event") != "start" or events[-1].get("event") != "result"
            or any(e.get("event") in {"start", "result"} for e in events[1:-1])):
        raise ValueError("Expected one complete trace")
    start, end = events[0], events[-1]
    if start.get("question") != check.question or start.get("as_of") != (
            check.as_of.isoformat() if check.as_of else None):
        raise ValueError("Trace question or cutoff differs from development check")
    snapshot = corpus.research_snapshot(start["snapshot"])
    observed = {}
    seen = []
    timeline = []
    def add(ref, evidence_id, left, right, document=None):
        source = corpus.inspect(evidence_id, snapshot=snapshot, as_of=check.as_of)
        if (type(left) is not int or type(right) is not int
                or not 0 <= left < right <= len(source["text"])):
            raise ValueError("Trace contains invalid offsets")
        if document is not None and source["document_id"] != document:
            raise ValueError("Trace contains inconsistent document ID")
        if ref in observed and observed[ref]["evidence_id"] != evidence_id:
            raise ValueError("Reference changed source")
        hit = {"reference": ref, "evidence_id": evidence_id, "document_id": source["document_id"],
               "publication_date": source["metadata"]["publication_date"],
               "title": source["metadata"]["title"], "span_start": left, "span_end": right,
               "text": source["text"][left:right], "rank": len(seen) + 1}
        seen.append(hit)
        observed[ref] = hit
        return hit
    for event in events[1:-1]:
        kind = event["event"]
        if kind == "search":
            hits = [add(h["reference"], h["evidence_id"], h["span_start"], h["span_end"],
                        h["document_id"]) for h in event["hits"]]
            timeline.append({"event": kind, "ms": event.get("ms"), "query": event["query"],
                             "methods": event.get("diagnostics", {}).get("selected_methods"),
                             "retrieval_ms": event.get("diagnostics", {}).get("elapsed_ms"),
                             "hits": [{"reference": h["reference"], "document_id": h["document_id"],
                                       "evidence_groups": [i + 1 for i, rank in enumerate(
                                           evidence_group_ranks(check, [h])) if rank is not None]}
                                      for h in hits]})
        elif kind == "read":
            if event["reference"] not in observed:
                raise ValueError("Read of unobserved evidence")
            add(event["reference"], event["evidence_id"], event["start"], event["end"])
            timeline.append(event)
        elif kind in {"model_call", "tool_call", "tool_error", "tool_denied", "runtime_error",
                      "search_repeated", "report_rejected", "report_required", "draft_recovered", "stop"}:
            timeline.append(event)
        elif kind == "graph_search":
            raise ValueError("This audit expects adaptive or unified search traces, not legacy graph calls")
    available = evidence_group_ranks(check, seen)
    cited = []
    report = end.get("report")
    if report:
        refs = {ref for finding in report["findings"] for ref in finding["references"]}
        for ref in sorted(refs):
            citation = report["citations"][ref]
            source_for(corpus, citation, snapshot, check.as_of)
            if ref not in observed or any(citation[k] != observed[ref][k] for k in (
                    "evidence_id", "span_start", "span_end", "text")):
                raise ValueError("Citation was not observed at these offsets")
            cited.append({**citation, "rank": len(cited) + 1})
    cited_ranks = evidence_group_ranks(check, cited)
    coverage = lambda ranks: sum(r is not None for r in ranks) / len(ranks)
    return {"case_id": check.case_id, "run_id": start["run_id"], "reason": end["reason"],
            "retrieved_group_matches": [r is not None for r in available],
            "cited_group_matches": [r is not None for r in cited_ranks],
            "retrieved_coverage": coverage(available), "cited_coverage": coverage(cited_ranks),
            "unique_references": len(observed), "timeline": timeline,
            "passages": ([{k: v for k, v in h.items() if k != "rank"} for h in observed.values()]
                         if include_passages else [])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--checks", type=Path, default=Path("data/investigation-model-development.jsonl"))
    parser.add_argument("--db", type=Path, default=Path("artifacts/bmw-development/corpus.sqlite3"))
    parser.add_argument("--include-passages", action="store_true", help="Include exact local passages for incomplete cases")
    args = parser.parse_args()
    benchmark = json.loads(args.benchmark.read_text())
    payload = {k: v for k, v in benchmark.items() if k != "benchmark_sha256"}
    if digest(payload) != benchmark.get("benchmark_sha256"):
        raise ValueError("Benchmark checksum mismatch")
    if benchmark.get("retrieval_mode") not in {"adaptive", "unified"}:
        raise ValueError("Expected adaptive or unified benchmark")
    checks = load_checks(args.checks)
    if digest([c.model_dump(mode="json") for c in checks]) != benchmark["checks_sha256"]:
        raise ValueError("Development checks differ from benchmark")
    by_id = {c.case_id: c for c in checks}
    corpus = Corpus(args.db, read_only=True)
    rows = []
    for case in benchmark["cases"]:
        raw = Path(case["trace"]).read_bytes()
        events = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
        for key in ("snapshot", "model", "model_digest", "graph_generation", "retrieval_mode"):
            if events[0].get(key) != benchmark.get(key):
                raise ValueError(f"Trace {key} mismatch")
        row = audit_trace(events, by_id[case["case_id"]], corpus,
                          include_passages=args.include_passages and not case["complete_cited_evidence_set"])
        if (row["run_id"] != case["run_id"] or row["reason"] != case["reason"]
                or row["cited_group_matches"] != case["cited_evidence_group_matches"]):
            raise ValueError("Trace result differs from benchmark")
        row["trace_sha256"] = hashlib.sha256(raw).hexdigest()
        if case["complete_cited_evidence_set"]:
            row.pop("timeline")
        rows.append(row)
    print(json.dumps({"status": "development_trace_diagnostic_only",
                      "mean_retrieved_coverage": mean(r["retrieved_coverage"] for r in rows),
                      "mean_cited_coverage": mean(r["cited_coverage"] for r in rows),
                      "cases": rows,
                      "limitations": ["Literal evidence-group coverage is not semantic accuracy.",
                                      "Only returned/read passages count, not internal candidates.",
                                      "Recorded tool error arguments/details can be truncated.",
                                      "Checksums and trace consistency are not authentication."]},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
