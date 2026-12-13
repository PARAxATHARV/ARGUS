"""Matched local end-to-end investigation model comparison on development questions."""
import argparse
import asyncio
import json
import tomllib
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from statistics import median, mean
from time import perf_counter

from argus.agent import Limits
from argus.alignment_benchmark import residency
from argus.claim_ledger import digest, write_ledger
from argus.cli import local_ollama
from argus.corpus import Corpus
from argus.investigator import investigate, write_trace
from argus.relationships import RelationshipIndex
from argus.retrieval_eval import evidence_group_ranks, load_checks
from argus.context_verification import source_for


def summarize_case(check, result, corpus, elapsed):
    events = result["events"]
    report = result["report"]
    hits = []
    used_refs = set()
    if report is not None:
        used_refs = {ref for finding in report["findings"] for ref in finding["references"]}
        for ref in sorted(used_refs):
            citation = report["citations"][ref]
            source_for(corpus, citation, result["snapshot"], check.as_of)
            hits.append({**citation, "rank": len(hits) + 1})
    ranks = evidence_group_ranks(check, hits)
    searches = [e for e in events if e["event"] == "search"]
    seen = {h["reference"] for e in searches for h in e["hits"]}
    seen.update(ref for e in events if e["event"] == "graph_search" for ref in e["references"])
    return {
        "case_id": check.case_id, "question": check.question,
        "as_of": check.as_of.isoformat() if check.as_of else None,
        "run_id": result["run_id"], "reason": result["reason"], "elapsed_seconds": elapsed,
        "accepted_draft": report is not None and result["reason"] == "draft_accepted",
        "model_calls": sum(e["event"] == "model_call" for e in events),
        "tool_calls": sum(e["event"] == "tool_call" for e in events),
        "search_calls": len(searches),
        "hybrid_search_calls": sum(e.get("strategy") == "rrf" for e in searches),
        "unified_search_calls": sum(e.get("strategy") == "unified-v1" for e in searches),
        "adaptive_search_calls": sum(e.get("strategy") == "adaptive-v1" for e in searches),
        "adaptive_method_combinations": dict(Counter(
            "+".join(e["diagnostics"]["selected_methods"]) for e in searches if e.get("strategy") == "adaptive-v1"
        )),
        "adaptive_method_executions": dict(Counter(
            method for e in searches if e.get("strategy") == "adaptive-v1"
            for method in e["diagnostics"]["executed_methods"]
        )),
        "automatic_graph_traversals": sum(e.get("diagnostics", {}).get("graph", {}).get("traversals", 0) for e in searches),
        "graph_candidate_hits": sum(e.get("diagnostics", {}).get("graph", {}).get("candidate_count", 0) for e in searches),
        "returned_graph_hits": sum(e.get("diagnostics", {}).get("graph", {}).get("returned_graph_hits", 0) for e in searches),
        "complete_graph_paths": sum(e.get("diagnostics", {}).get("graph", {}).get("complete_returned_paths", 0) for e in searches),
        "parent_expansions": sum(e.get("diagnostics", {}).get("parent_expansions", 0) for e in searches),
        "reranked_candidates": sum(e.get("diagnostics", {}).get("reranked_candidates", 0) for e in searches),
        "source_scoped_calls": sum(e.get("source_format") is not None for e in searches),
        "document_followup_calls": sum(e.get("document_scope") is not None for e in searches),
        "graph_calls": sum(e["event"] == "graph_search" for e in events),
        "repeated_searches": sum(e["event"] == "search_repeated" for e in events),
        "tool_errors": sum(e["event"] in {"tool_error", "tool_denied"} for e in events),
        "decoded_submissions": sum(e["event"] == "submission_transport_decoded" for e in events),
        "unique_retrieved_references": len(seen),
        "cited_references": len(used_refs),
        "finding_count": len(report["findings"]) if report is not None else 0,
        "gap_count": len(report["gaps"]) if report is not None else 0,
        "cited_evidence_group_matches": [rank is not None for rank in ranks],
        "cited_evidence_coverage": sum(rank is not None for rank in ranks) / len(ranks),
        "complete_cited_evidence_set": all(rank is not None for rank in ranks),
        "semantic_review": "pending",
        "report": report, "search_events": searches,
    }


def summarize(rows):
    if not rows:
        raise ValueError("No benchmark rows")
    timings = sorted(r["elapsed_seconds"] for r in rows)
    return {
        "cases": len(rows), "accepted_drafts": sum(r["accepted_draft"] for r in rows),
        "complete_cited_evidence_sets": sum(r["complete_cited_evidence_set"] for r in rows),
        "mean_cited_evidence_coverage": mean(r["cited_evidence_coverage"] for r in rows),
        "stop_reasons": dict(Counter(r["reason"] for r in rows)),
        "model_calls": sum(r["model_calls"] for r in rows),
        "tool_calls": sum(r["tool_calls"] for r in rows),
        "tool_errors": sum(r["tool_errors"] for r in rows),
        "decoded_submissions": sum(r.get("decoded_submissions", 0) for r in rows),
        "hybrid_search_calls": sum(r.get("hybrid_search_calls", 0) for r in rows),
        "source_scoped_calls": sum(r.get("source_scoped_calls", 0) for r in rows),
        "document_followup_calls": sum(r.get("document_followup_calls", 0) for r in rows),
        **{key: sum(r.get(key, 0) for r in rows) for key in (
            "unified_search_calls", "adaptive_search_calls", "automatic_graph_traversals", "graph_candidate_hits",
            "returned_graph_hits", "complete_graph_paths", "parent_expansions", "reranked_candidates")},
        **{key: dict(sum((Counter(r.get(key, {})) for r in rows), Counter()))
           for key in ("adaptive_method_combinations", "adaptive_method_executions")},
        "median_seconds": median(timings),
        "p95_seconds_nearest_rank": timings[(95 * len(timings) + 99) // 100 - 1],
        "semantic_accuracy": None,
    }


async def run_cases(checks, corpus, *, db, snapshot, graph_generation, model_name,
                    model_digest, context_tokens, limits, model_cache, trace_dir,
                    enhanced_search=False, retrieval_mode="legacy", decode_submission_arrays=False,
                    source_followup=False):
    rows = []
    for check in checks:
        start = perf_counter()
        result = await investigate(
            check.question, db=db, snapshot=snapshot, as_of=check.as_of,
            model_name=model_name, model_cache=model_cache, limits=limits,
            strategy="agent", context_tokens=context_tokens,
            graph_generation=graph_generation, use_graph=True,
            enable_reranker=False, enable_checkpoints=False, enable_enhanced_search=enhanced_search,
            retrieval_mode=retrieval_mode, decode_submission_arrays=decode_submission_arrays,
            enable_source_followup=source_followup,
        )
        elapsed = perf_counter() - start
        result["model_digest"] = model_digest
        trace = write_trace(result, trace_dir)
        row = summarize_case(check, result, corpus, elapsed)
        rows.append({**row, "trace": str(trace)})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("artifacts/bmw-development/corpus.sqlite3"))
    parser.add_argument("--snapshot", type=int, default=32)
    parser.add_argument("--graph-generation", type=int, default=5)
    parser.add_argument("--checks", type=Path, default=Path("data/investigation-model-development.jsonl"))
    parser.add_argument("--config", type=Path, default=Path("configs/phase2.toml"))
    parser.add_argument("--model-cache", type=Path, default=Path("artifacts/models"))
    parser.add_argument("--model", choices=("qwen3.5:4b", "qwen3.5:9b"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--enhanced-search", action="store_true")
    parser.add_argument("--retrieval-mode", choices=("adaptive", "unified", "legacy"), default="legacy")
    parser.add_argument("--decode-submission-arrays", action="store_true")
    parser.add_argument("--source-followup", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Choose a new benchmark output path")
    checks = load_checks(args.checks)
    if len(checks) > 20:
        raise ValueError("Limit this development pilot to 20 cases")
    corpus = Corpus(args.db, read_only=True)
    snapshot = corpus.research_snapshot(args.snapshot)
    if RelationshipIndex.open(corpus, snapshot, args.graph_generation) is None:
        raise ValueError("Required graph generation is absent")
    with args.config.open("rb") as stream:
        config = tomllib.load(stream)
    limits = Limits(**config["limits"])
    context_tokens = config["context_tokens"]
    artifact = next((x for x in local_ollama("/api/tags")["models"] if x["name"] == args.model), None)
    if artifact is None:
        raise ValueError("Required local model is missing")
    before = residency()
    started = perf_counter()
    rows = asyncio.run(run_cases(
        checks, corpus, db=args.db, snapshot=snapshot, graph_generation=args.graph_generation,
        model_name=args.model, model_digest=artifact["digest"], context_tokens=context_tokens,
        limits=limits, model_cache=args.model_cache,
        trace_dir=args.output.parent / (args.output.stem + "-traces"),
        enhanced_search=args.enhanced_search, retrieval_mode=args.retrieval_mode,
        decode_submission_arrays=args.decode_submission_arrays, source_followup=args.source_followup,
    ))
    after = residency()
    payload = {
        "schema": "argus-investigator-model-development-v1",
        "model": args.model, "model_digest": artifact["digest"],
        "model_details": artifact.get("details"), "model_file_bytes": artifact.get("size"),
        "snapshot": snapshot, "graph_generation": args.graph_generation,
        "context_tokens": context_tokens, "limits": asdict(limits),
        "strategy": "agent", "reranker": args.retrieval_mode in {"adaptive", "unified"}, "checkpoints": False,
        "retrieval_mode": args.retrieval_mode,
        "decode_submission_arrays": args.decode_submission_arrays,
        "source_followup_enabled": args.source_followup,
        "enhanced_search": args.enhanced_search,
        "checks_sha256": digest([c.model_dump(mode="json") for c in checks]),
        "elapsed_seconds": perf_counter() - started,
        "ollama_residency_before": before, "ollama_residency_after": after,
        "summary": summarize(rows), "cases": rows,
        "limitations": [
            "Existing development checks and two previously used questions, not frozen or independent gold.",
            "Expected source groups are checked by document ID and literal terms in cited text; this is a coverage proxy, not factual accuracy or semantic citation support.",
            "All reports remain unverified drafts. No automatic model selection.",
            "One run per question; memory snapshots are not peak unified memory. Quantization may differ.",
        ],
    }
    write_ledger({**payload, "benchmark_sha256": digest(payload)}, args.output)
    print(json.dumps({k: v for k, v in payload.items() if k != "cases"} | {
        "output": str(args.output),
        "cases": [{k: v for k, v in row.items() if k not in {"report", "search_events"}} | {
            "findings": row["report"]["findings"] if row["report"] else [],
            "gaps": row["report"]["gaps"] if row["report"] else [],
            "cited_documents": sorted({c["document_id"] for c in row["report"]["citations"].values()})
                               if row["report"] else [],
        } for row in rows],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
