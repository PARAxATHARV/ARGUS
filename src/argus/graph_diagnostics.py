"""Local diagnostics for relation grounding; no graph or cache writes."""
import argparse
import asyncio
import json
from pathlib import Path

from langsmith import tracing_context

from argus.agent import local_model
from argus.cli import local_ollama
from argus.corpus import Corpus
from argus.full_graph import active_windows, cache_lookup, extraction_configuration
from argus.ingestion import stable_id
from argus.relation_extraction import (
    Extraction, PROMPT, load_aliases,
)
from argus.relationships import alias_index
from argus.relation_diagnostics import inspect_proposal


async def replay_window(window, cached, model, aliases):
    # The original NER mention order and text are available in the existing cache.
    with tracing_context(enabled=False):
        result = await model.ainvoke([("system", PROMPT), ("human", json.dumps({
            "evidence": window["excerpt"],
            "mentions": [{"text": hit["text"], "label": hit["label"]} for hit in cached["mentions"]],
        }, ensure_ascii=False))])
    extracted = Extraction.model_validate_json(result.content)
    return {
        "document_id": window["document_id"], "chunk_id": window["chunk_id"],
        "evidence_id": window["evidence_id"], "anchor": window["anchor"],
        "span_start": window["start_char"], "excerpt": window["excerpt"],
        "original_proposed_count": cached["proposed"], "original_rejected_count": cached["rejected"],
        "original_proposals_available": "proposal_diagnostics" in cached,
        "original_proposal_diagnostics": cached.get("proposal_diagnostics"),
        "replayed_proposals": [inspect_proposal(window, c, aliases) for c in extracted.relations],
    }


async def diagnose(corpus, snapshot, aliases, model_name, model_digest, *, max_windows):
    if max_windows < 1:
        raise ValueError("max-windows must be positive")
    config = extraction_configuration(aliases, model_name, model_digest)
    key = stable_id(config)
    windows = active_windows(corpus, snapshot)
    with corpus.connection() as conn:
        if not conn.execute("SELECT 1 FROM sqlite_master WHERE name='graph_window_cache'").fetchone():
            raise ValueError("No extraction cache; run graph-build first.")
    cached = [(w, cache_lookup(corpus, key, w["chunk_id"])) for w in windows]
    failed = [(w, r) for w, r in cached if r is not None and r["rejected"]]
    linked = alias_index(aliases)
    model = None
    records = []
    for window, result in failed[:max_windows]:
        if "proposal_diagnostics" in result:
            records.append({
                "document_id": window["document_id"], "chunk_id": window["chunk_id"],
                "evidence_id": window["evidence_id"], "anchor": window["anchor"],
                "span_start": window["start_char"], "excerpt": window["excerpt"],
                "original_proposed_count": result["proposed"],
                "original_rejected_count": result["rejected"],
                "original_proposals_available": True,
                "original_proposal_diagnostics": result["proposal_diagnostics"],
                "replayed_proposals": None,
            })
        else:
            if model is None:
                model = local_model(model_name, 60, format=Extraction.model_json_schema(), num_predict=700)
            records.append(await replay_window(window, result, model, linked))
    return {
        "snapshot": snapshot, "config_key": key, "model_digest": model_digest,
        "total_windows": len(windows), "cached_windows": sum(r is not None for _, r in cached),
        "windows_with_rejections": len(failed), "inspected_windows": len(records),
        "note": "Replay is a new inference, not a reconstruction of missing original proposals.",
        "records": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("artifacts/bmw-development/corpus.sqlite3"))
    parser.add_argument("--snapshot", type=int, required=True)
    parser.add_argument("--aliases", type=Path, default=Path("data/development-entity-aliases.json"))
    parser.add_argument("--model", default="qwen3.5:4b")
    parser.add_argument("--max-windows", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Choose a new diagnostic output path")
    artifact = next((x for x in local_ollama("/api/tags")["models"] if x["name"] == args.model), None)
    if artifact is None:
        raise ValueError("Configured local model is missing")
    report = asyncio.run(diagnose(Corpus(args.db, read_only=True), args.snapshot,
                                  load_aliases(args.aliases), args.model, artifact["digest"],
                                  max_windows=args.max_windows))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)
        file.write("\n")
    print(json.dumps({k: v for k, v in report.items() if k != "records"} | {
        "output": str(args.output),
        "windows": [{
            "document_id": r["document_id"],
            "original_proposed": r["original_proposed_count"],
            "original_rejected": r["original_rejected_count"],
            "diagnostic_origin": "original" if r["original_proposals_available"] else "replay",
            "reasons": [p["reason"] for p in (r["original_proposal_diagnostics"]
                        if r["original_proposals_available"] else r["replayed_proposals"])],
        } for r in report["records"]],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
