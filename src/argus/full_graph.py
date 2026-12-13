"""Resumable full-corpus NER/relation extraction with immutable graph publication."""
import json
import sys
from pathlib import Path
from time import perf_counter

from langsmith import tracing_context

from argus.agent import local_model
from argus.corpus import ACTIVE, CANDIDATES, Corpus
from argus.ingestion import stable_id
from argus.ner import MODEL_ID as NER_ID, MODEL_REVISION as NER_REVISION, DistilBertNER
from argus.relation_extraction import EXTRACTOR_VERSION, PROMPT, Extraction
from argus.relationships import alias_index, graph_build, publish_graph
from argus.relation_diagnostics import inspect_proposal

CACHE_SCHEMA = """
CREATE TABLE IF NOT EXISTS graph_window_cache (
    config_key TEXT NOT NULL,
    chunk_id TEXT NOT NULL REFERENCES chunks(chunk_id),
    result TEXT NOT NULL,
    PRIMARY KEY (config_key, chunk_id)
);
"""


def active_windows(corpus: Corpus, snapshot: int):
    pinned = corpus.research_snapshot(snapshot)
    with corpus.connection() as conn:
        return [dict(row) for row in conn.execute(
            ACTIVE + CANDIDATES + " ORDER BY v.document_id, c.chunk_id", (pinned, None, None))]


def extraction_configuration(aliases, model_name, model_digest):
    return {"scope": "all_canonical_windows", "cache_version": "window-cache-v1",
            "extractor": EXTRACTOR_VERSION, "prompt_sha": stable_id(PROMPT),
            "model": model_name, "model_digest": model_digest, "ner": NER_ID,
            "ner_revision": NER_REVISION, "aliases": aliases, "num_predict": 700,
            "model_context": 4096}


def cache_lookup(corpus, config_key, chunk_id):
    with corpus.connection() as conn:
        row = conn.execute("SELECT result FROM graph_window_cache WHERE config_key=? AND chunk_id=?",
                           (config_key, chunk_id)).fetchone()
    return json.loads(row["result"]) if row else None


def cache_store(corpus, config_key, chunk_id, result):
    with corpus.connection() as conn:
        conn.execute("INSERT OR IGNORE INTO graph_window_cache VALUES (?,?,?)",
                     (config_key, chunk_id, json.dumps(result, ensure_ascii=False)))


async def extract_window(window, ner, model, aliases):
    text = window["excerpt"]
    mentions = []
    hits = ner.mentions(text)
    for hit in hits:
        start, end = hit["start"], hit["end"]
        if not 0 <= start < end <= len(text) or hit["text"] != text[start:end]:
            raise ValueError("Invalid NER mention offsets")
        mentions.append({**hit, "evidence_id": window["evidence_id"],
                         "start": window["start_char"] + start, "end": window["start_char"] + end})
    with tracing_context(enabled=False):
        result = await model.ainvoke([("system", PROMPT), ("human", json.dumps({
            "evidence": text, "mentions": [{"text": hit["text"], "label": hit["label"]} for hit in hits],
        }, ensure_ascii=False))])
    extracted = Extraction.model_validate_json(result.content)
    diagnostics = [inspect_proposal(window, candidate, aliases) for candidate in extracted.relations]
    edges = [item["assertion"] for item in diagnostics if item["assertion"] is not None]
    return {"mentions": mentions, "edges": edges, "rejected": len(diagnostics) - len(edges),
            "proposed": len(diagnostics), "proposal_diagnostics": diagnostics}


async def build_full_graph(corpus: Corpus, snapshot: int, aliases: list[dict],
                           cache: Path, model_name: str, model_digest: str, *,
                           max_new_windows: int | None = None) -> dict:
    if max_new_windows is not None and max_new_windows < 1:
        raise ValueError("max-new-windows must be positive")
    started = perf_counter()
    windows = active_windows(corpus, snapshot)
    if not windows:
        raise ValueError("No active canonical windows")
    config = extraction_configuration(aliases, model_name, model_digest)
    config_key = stable_id(config)
    build_key = stable_id(snapshot, config, [w["chunk_id"] for w in windows])
    existing = graph_build(corpus, key=build_key)
    if existing is not None:
        return {"status": "unchanged", "snapshot": snapshot, "generation": existing["generation"],
                **json.loads(existing["metadata"]), "new_windows_this_run": 0}
    with corpus.connection() as conn:
        conn.executescript(CACHE_SCHEMA)
    edges, mentions = {}, {}
    linked = alias_index(aliases)
    model = ner = None
    reused = created = proposed = rejected = completed = 0
    for window in windows:
        result = cache_lookup(corpus, config_key, window["chunk_id"])
        if result is None:
            if max_new_windows is not None and created >= max_new_windows:
                continue
            if ner is None:
                ner = DistilBertNER(cache)
                model = local_model(model_name, 60, format=Extraction.model_json_schema(), num_predict=700)
            try:
                result = await extract_window(window, ner, model, linked)
            except Exception as exc:
                raise ValueError(f"Extraction failed at {window['document_id']} {window['chunk_id']}; "
                                 f"previous successful windows retained: {exc}") from exc
            cache_store(corpus, config_key, window["chunk_id"], result)
            created += 1
            if created % 10 == 0:
                print(f"Full graph: {created} new windows cached", file=sys.stderr, flush=True)
        else:
            reused += 1
        completed += 1
        proposed += result["proposed"]
        rejected += result["rejected"]
        for edge in result["edges"]:
            edges[edge["assertion_id"]] = edge
        for mention in result["mentions"]:
            key = (mention["evidence_id"], mention["start"], mention["end"], mention["label"])
            mentions[key] = mention
    metadata = {**config, "config_key": config_key, "documents": sorted({w["document_id"] for w in windows}),
                "windows": len(windows), "completed_windows": completed,
                "reused_windows": reused, "new_windows": created,
                "mentions": len(mentions), "assertions": len(edges),
                "proposed_candidates": proposed, "rejected_candidates": rejected,
                "elapsed_seconds": perf_counter() - started}
    if completed != len(windows):
        return {"status": "partial_cache_only", "snapshot": snapshot, "generation": None, **metadata}
    generation = publish_graph(corpus, snapshot, build_key, metadata, list(edges.values()), list(mentions.values()))
    return {"status": "indexed", "snapshot": snapshot, "generation": generation, **metadata}
