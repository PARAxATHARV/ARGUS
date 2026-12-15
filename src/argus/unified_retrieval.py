"""Unified read-only hybrid, graph and parent-context retrieval over existing indexes."""
from datetime import date
import re
from time import perf_counter

from argus.ranking import reciprocal_rank_fusion, rerank_passages
from argus.relationships import entity_key

VERSION = "unified-v1"
ADAPTIVE_VERSION = "adaptive-v1"
METHODS = ("bm25", "dense", "graph")


def validate_methods(methods):
    if not methods or len(methods) != len(set(methods)) or set(methods) - set(METHODS):
        raise ValueError("Select one or more distinct methods from bm25, dense, graph")
    return tuple(m for m in METHODS if m in methods)
CANDIDATE_K = 20
TOP_K = 3
GRAPH_CANDIDATE_K = 12
PARENT_SIDE_CHARS = 180
PARENT_MAX_CHARS = 1100


def names_in(text, names):
    """Match complete visible names/aliases, never infer an unreviewed alias."""
    normalized = entity_key(text)
    found = []
    for label, canonical in names.items():
        match = re.search(r"(?<!\w)" + re.escape(label) + r"(?!\w)", normalized)
        if match:
            found.append((match.start(), -len(label), canonical))
    return list(dict.fromkeys(item[2] for item in sorted(found)))


def graph_candidates(graph, query, fused, *, as_of, source_format, corpus, snapshot, document_id=None):
    info = {"status": "unavailable" if graph is None else "no_matching_entity",
            "generation": graph.generation if graph is not None else None,
            "seeds": [], "query_seeds": [], "candidate_count": 0, "paths": 0,
            "traversals": 0, "expansion_limit_reached": False}
    if graph is None:
        return [], [], info
    edges = graph.edges(as_of)
    visible = {entity_key(edge[key]): edge[key] for edge in edges for key in ("subject", "object")}
    names = dict(visible)
    for label, choices in graph.aliases.items():
        # Ambiguous aliases must not become seeds, even if only one is visible.
        if len(choices) == 1:
            canonical = visible.get(entity_key(next(iter(choices))))
            if canonical:
                names[label] = canonical
        else:
            names.pop(label, None)
    explicit = names_in(query, names)[:3]
    seeds = explicit or list(dict.fromkeys(name for hit in fused[:3]
                                         for name in names_in(hit["text"], names)))[:3]
    info.update(seeds=seeds, query_seeds=explicit)
    if not seeds:
        return [], [], info
    candidates = {}
    paths = []
    def collect(result, targeted):
        info["traversals"] += 1
        info["expansion_limit_reached"] |= result.get("expansion_limit_reached", False)
        for path in result["paths"]:
            bundle = []
            for step in path["steps"]:
                edge = step["assertion"]
                hit = edge["source"]
                source = corpus.inspect(hit["evidence_id"], snapshot=snapshot, as_of=as_of)
                if source_format and source["metadata"]["format"] != source_format:
                    break
                if document_id is not None and source["document_id"] != document_id:
                    break
                bundle.append((hit, {"assertion_id": edge["assertion_id"],
                                     "subject": edge["subject"], "predicate": edge["predicate"],
                                     "object": edge["object"], "polarity": edge["polarity"],
                                     "modality": edge["modality"], "time_text": edge["time_text"],
                                     "forward": step["forward"]}))
            else:
                ids = list(dict.fromkeys(hit["chunk_id"] for hit, _ in bundle))
                if len(set(candidates) | set(ids)) > GRAPH_CANDIDATE_K:
                    continue
                for hit, relation in bundle:
                    item = candidates.setdefault(hit["chunk_id"], {**hit, "graph_assertions": []})
                    if relation not in item["graph_assertions"]:
                        item["graph_assertions"].append(relation)
                if ids:
                    paths.append({"entities": path["entities"], "chunks": ids, "targeted": targeted})
    # Prioritize explicit endpoints; no automatic claim that a path proves causation.
    if len(explicit) >= 2:
        for i, seed in enumerate(explicit):
            for target in explicit[i + 1:]:
                collect(graph.search(seed, target=target, depth=3, limit=2, as_of=as_of), True)
    if not paths:
        for seed in seeds:
            collect(graph.search(seed, depth=2, limit=3, as_of=as_of), False)
    info.update(status="candidates_found" if candidates else "no_eligible_path",
                candidate_count=len(candidates), paths=len(paths))
    return list(candidates.values()), paths, info


def parent_context(corpus, hit, snapshot, as_of, *, side_chars=PARENT_SIDE_CHARS):
    source = corpus.inspect(hit["evidence_id"], snapshot=snapshot, as_of=as_of)
    start, end = hit["span_start"], hit["span_end"]
    text = source["text"]
    if not 0 <= start < end <= len(text) or hit["text"] != text[start:end] or hit["sha256"] != source["sha256"]:
        raise ValueError("Retrieved child differs from the original source")
    room = max(0, PARENT_MAX_CHARS - (end - start))
    left = min(start, side_chars, room // 2)
    right = min(len(text) - end, side_chars, room - left)
    a, b = start - left, end + right
    # Keep offsets exact; extend only within the stored parent span (page/section/row).
    return {**hit, "child_span_start": start, "child_span_end": end,
            "span_start": a, "span_end": b, "text": text[a:b],
            "parent_chars": len(text), "format": source["metadata"]["format"]}


def overlaps(a, b):
    # Avoid near-identical windows; preserve genuinely distinct passages from a long parent.
    if a["evidence_id"] != b["evidence_id"]:
        return False
    overlap = max(0, min(a["span_end"], b["span_end"]) - max(a["span_start"], b["span_start"]))
    return overlap >= .8 * min(a["span_end"] - a["span_start"], b["span_end"] - b["span_start"])


def retrieve_unified(corpus, query, *, encoder, reranker, graph=None, snapshot,
                     as_of: date | None = None, source_format=None, methods=METHODS, document_id=None,
                     candidate_k=CANDIDATE_K, top_k=TOP_K, context_chars=PARENT_SIDE_CHARS):
    methods = validate_methods(methods)
    if not 1 <= top_k <= min(8, candidate_k) or not 1 <= candidate_k <= 40 or not 0 <= context_chars <= 400:
        raise ValueError("Invalid retrieval depth or context range")
    if graph is not None and graph.snapshot != snapshot:
        raise ValueError("Graph snapshot differs from retrieval snapshot")
    start = perf_counter()
    scope = dict(snapshot=snapshot, as_of=as_of, source_format=source_format, top_k=candidate_k)
    if document_id is not None:
        scope["document_id"] = document_id
    lexical = corpus.retrieve(query, "bm25", **scope)["hits"] if "bm25" in methods else []
    dense = corpus.retrieve(query, "dense", encoder=encoder, **scope)["hits"] if "dense" in methods else []
    first = reciprocal_rank_fusion({"bm25": lexical, "dense": dense})
    if "graph" in methods:
        graph_hits, paths, info = graph_candidates(graph, query, first, as_of=as_of,
                                                   source_format=source_format, corpus=corpus, snapshot=snapshot, document_id=document_id)
    else:
        graph_hits, paths = [], []
        info = {"status": "not_selected", "generation": None, "seeds": [], "query_seeds": [],
                "candidate_count": 0, "paths": 0, "traversals": 0, "expansion_limit_reached": False}
    fused = reciprocal_rank_fusion({"bm25": lexical, "dense": dense, "graph": graph_hits})
    ranked = (rerank_passages(query, fused, reranker) if fused and reranker is not None
              else [{**hit, "relevance_logit": None} for hit in fused])
    rank_by_id = {hit["chunk_id"]: i for i, hit in enumerate(ranked)}
    # Preserve a complete explicit-endpoint candidate path, if it fits. The
    # best path by learned relevance is not a verified relation or answer.
    targeted = [p for p in paths if p["targeted"] and len(p["chunks"]) <= top_k]
    selected = []
    if targeted:
        best = min(targeted, key=lambda p: sum(rank_by_id[k] for k in p["chunks"]) / len(p["chunks"]))
        for key in best["chunks"]:
            selected.append(parent_context(corpus, ranked[rank_by_id[key]], snapshot, as_of, side_chars=context_chars))
    for hit in ranked:
        if len(selected) >= top_k:
            break
        if any(hit["chunk_id"] == old["chunk_id"] for old in selected):
            continue
        expanded = parent_context(corpus, hit, snapshot, as_of, side_chars=context_chars)
        if any(overlaps(expanded, old) for old in selected):
            continue
        selected.append(expanded)
    selected.sort(key=lambda hit: rank_by_id[hit["chunk_id"]])
    # Fusion retains the first retriever's copy of each window. Restore the
    # selected graph evidence even when a text retriever returned that window first.
    relations = {h["chunk_id"]: h["graph_assertions"] for h in graph_hits}
    hits = [{**hit, "rank": i, "graph_assertions": relations.get(hit["chunk_id"], [])}
            for i, hit in enumerate(selected, 1)]
    graph_ids = relations.keys()
    returned = {h["chunk_id"] for h in hits}
    info["returned_graph_hits"] = len(returned & graph_ids)
    # Paths are exposed only if every step has an actual returned citation.
    complete_paths = [p for p in paths if set(p["chunks"]) <= returned]
    info["complete_returned_paths"] = len(complete_paths)
    info["returned_paths"] = complete_paths
    def spans(items):
        return [{k: hit[k] for k in ("evidence_id", "document_id", "span_start", "span_end")} for hit in items]
    return {"snapshot": snapshot, "strategy": VERSION, "hits": hits,
            "diagnostics": {"version": VERSION, "selected_methods": list(methods),
                            "document_scope": document_id,
                            "executed_methods": [m for m in methods if m != "graph" or graph is not None],
                            "lexical_candidates": len(lexical),
                            "dense_candidates": len(dense), "fused_candidates": len(fused),
                            "reranked_candidates": len(ranked),
                            "candidate_spans": spans(fused), "reranked_spans": spans(ranked),
                            "unscored_candidates": sum(h["relevance_logit"] is None for h in ranked),
                            "graph": info, "parent_expansions": sum(
                                h["span_start"] != h["child_span_start"] or h["span_end"] != h["child_span_end"]
                                for h in hits),
                            "returned_chars": sum(len(h["text"]) for h in hits),
                            "elapsed_ms": (perf_counter() - start) * 1000}}
