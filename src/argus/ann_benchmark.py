"""Development-only comparison of exact cosine and local Chroma HNSW.

The SQLite corpus remains authoritative. Never re-embed stored passages or use
the frozen evaluation files. Each cutoff gets its own eligible candidate set.
"""
import argparse
import hashlib
import json
import platform
import resource
import sys
from dataclasses import dataclass
from datetime import date
from importlib.metadata import version
from pathlib import Path
from statistics import median, mean
from time import perf_counter_ns
from uuid import uuid4

import numpy as np

from argus.corpus import ACTIVE, CANDIDATES, Corpus
from argus.embeddings import Encoder, MiniLM
from argus.ranking import distinct_evidence
from argus.retrieval_eval import evidence_group_ranks, load_checks

CHROMA_VERSION = "1.5.9"
HNSW = {
    "space": "cosine", "ef_construction": 100, "ef_search": 100,
    "max_neighbors": 16, "num_threads": 1, "batch_size": 4,
    "sync_threshold": 10,
}


def elapsed(start):
    return (perf_counter_ns() - start) / 1e6


def peak_rss_bytes():
    # Darwin reports bytes; Linux reports KiB. This is process lifetime RSS.
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return raw if sys.platform == "darwin" else raw * 1024 if sys.platform.startswith("linux") else None


def timing_summary(values):
    return {"first_ms": values[0], "median_ms": median(values),
            "p95_ms": float(np.percentile(values, 95)), "samples_ms": values}


@dataclass
class Population:
    ids: list[str]
    matrix: np.ndarray
    passages: dict[str, dict]
    fingerprint: str

    def hits(self, ids):
        return [{**self.passages[key], "rank": rank}
                for rank, key in enumerate(ids, 1)]


def load_population(corpus: Corpus, encoder: Encoder, snapshot: int,
                    as_of: date | None = None) -> Population:
    day = as_of.isoformat() if as_of else None
    with corpus.connection() as database:
        database.execute("BEGIN")
        if not 0 <= snapshot <= corpus.latest(database):
            raise ValueError("Invalid snapshot")
        corpus.check_encoder(database, encoder)
        rows = list(database.execute(ACTIVE + CANDIDATES + " ORDER BY c.chunk_id",
                                     (snapshot, day, day)))
    ids = [row["chunk_id"] for row in rows]
    vectors = [np.frombuffer(row["vector"], dtype="<f4") for row in rows]
    matrix = np.stack(vectors) if vectors else np.empty((0, 0), dtype="<f4")
    if len(matrix) and (not np.isfinite(matrix).all() or
                        not np.allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-4)):
        raise ValueError("Corpus contains invalid or non-normalized vectors")
    digest = hashlib.sha256()
    for key, row in zip(ids, rows, strict=True):
        digest.update(key.encode("utf-8") + b"\0" + row["vector"])
    passages = {row["chunk_id"]: {"chunk_id": row["chunk_id"],
                "evidence_id": row["evidence_id"], "document_id": row["document_id"],
                "text": row["excerpt"], "anchor": row["anchor"]}
                for row in rows}
    return Population(ids, matrix, passages, digest.hexdigest())


def exact_neighbors(pop: Population, query: np.ndarray, k: int) -> list[str]:
    if not pop.ids:
        return []
    scores = pop.matrix @ query
    return sorted(pop.ids, key=dict(zip(pop.ids, -scores, strict=True)).__getitem__)[:k]


def neighbor_recall(exact: list[str], approximate: list[str]) -> float | None:
    if not exact:
        return None  # Undefined, not artificially perfect.
    return len(set(exact) & set(approximate)) / len(exact)


def index_bytes(path):
    return sum(file.stat().st_size for file in path.rglob("*") if file.is_file())


class LocalHNSW:
    def __init__(self, path: Path):
        import chromadb
        from chromadb.config import Settings

        if version("chromadb") != CHROMA_VERSION:
            raise ValueError(f"Expected chromadb=={CHROMA_VERSION}")
        if path.exists():
            raise ValueError("Benchmark index path must be fresh")
        self.path = path
        self.client = chromadb.PersistentClient(
            path=str(path), settings=Settings(anonymized_telemetry=False))
        self.collection = self.client.create_collection(
            name="argus-ann", embedding_function=None,
            configuration={"hnsw": dict(HNSW)})

    def add(self, pop: Population, selected: set[str]):
        positions = [i for i, key in enumerate(pop.ids) if key in selected]
        if len(positions) != len(selected):
            raise ValueError("Unknown vector IDs")
        for offset in range(0, len(positions), 256):
            batch = positions[offset:offset + 256]
            self.collection.add(ids=[pop.ids[i] for i in batch],
                                embeddings=pop.matrix[batch].tolist())

    def check_membership(self, pop: Population):
        actual = self.collection.get(include=[])["ids"]
        if len(actual) != len(pop.ids) or set(actual) != set(pop.ids):
            raise ValueError("HNSW and exact populations differ")

    def query(self, query: np.ndarray, k: int, eligible: set[str]):
        if not eligible:
            return []
        result = self.collection.query(query_embeddings=[query.tolist()],
                                       n_results=min(k, len(eligible)), include=["distances"])
        ids = result["ids"][0]
        if len(ids) != min(k, len(eligible)) or len(set(ids)) != len(ids) or set(ids) - eligible:
            raise ValueError("Invalid or incomplete HNSW result")
        return ids

    def update(self, old: Population, new: Population):
        old_ids, new_ids = set(old.ids), set(new.ids)
        # Stable chunk IDs must not refer to different vectors.
        old_pos = {key: i for i, key in enumerate(old.ids)}
        new_pos = {key: i for i, key in enumerate(new.ids)}
        for key in old_ids & new_ids:
            if not np.array_equal(old.matrix[old_pos[key]], new.matrix[new_pos[key]]):
                raise ValueError("Vector changed under a stable chunk ID")
        removed = sorted(old_ids - new_ids)
        for offset in range(0, len(removed), 256):
            self.collection.delete(ids=removed[offset:offset + 256])
        self.add(new, new_ids - old_ids)
        return {"added": len(new_ids - old_ids), "removed": len(removed),
                "unchanged": len(old_ids & new_ids)}


def benchmark(corpus, checks, encoder, root, *, snapshot, top_k, candidate_k,
              repeats, previous_snapshot=None):
    if not (1 <= top_k <= candidate_k <= 100 and 1 <= repeats <= 100):
        raise ValueError("Require 1 <= top-k <= candidate-k <= 100 and 1 <= repeats <= 100")
    pinned = corpus.research_snapshot(snapshot)
    if previous_snapshot is not None and not 1 <= previous_snapshot < pinned:
        raise ValueError("Previous snapshot must precede the selected snapshot")
    root.mkdir(parents=True, exist_ok=False)
    groups = {}
    populations = []
    results = []
    for check in checks:
        cutoff = check.as_of
        if cutoff not in groups:
            start = perf_counter_ns()
            pop = load_population(corpus, encoder, pinned, cutoff)
            load_ms = elapsed(start)
            path = root / f"population-{len(groups)}"
            start = perf_counter_ns()
            index = LocalHNSW(path)
            index.add(pop, set(pop.ids))
            build_ms = elapsed(start)
            index.check_membership(pop)
            groups[cutoff] = (pop, index, set(pop.ids))
            populations.append({"as_of": cutoff.isoformat() if cutoff else None,
                                "windows": len(pop.ids), "fingerprint": pop.fingerprint,
                                "exact_load_ms": load_ms, "exact_vector_bytes": pop.matrix.nbytes,
                                "chroma_build_ms": build_ms, "chroma_storage_bytes": index_bytes(path),
                                "process_peak_rss_bytes": peak_rss_bytes()})
        pop, index, eligible = groups[cutoff]
        start = perf_counter_ns()
        query = encoder.encode([check.question])[0]
        encode_ms = elapsed(start)
        if not np.isfinite(query).all() or not np.isclose(np.linalg.norm(query), 1, atol=1e-4):
            raise ValueError("Invalid or non-normalized query vector")
        if pop.ids and pop.matrix.shape[1] != query.shape[0]:
            raise ValueError("Query and stored vector dimensions differ")
        exact_times, ann_times, overlaps, depth_overlaps = [], [], [], []
        runs = []
        for iteration in range(repeats):
            # Alternate execution order to reduce systematic first-call bias.
            def run_exact():
                start = perf_counter_ns()
                ids = exact_neighbors(pop, query, candidate_k)
                exact_times.append(elapsed(start))
                return ids
            def run_ann():
                start = perf_counter_ns()
                ids = index.query(query, candidate_k, eligible)
                ann_times.append(elapsed(start))
                return ids
            if iteration % 2:
                ann, exact = run_ann(), run_exact()
            else:
                exact, ann = run_exact(), run_ann()
            overlaps.append(neighbor_recall(exact[:top_k], ann[:top_k]))
            depth_overlaps.append(neighbor_recall(exact, ann))
            methods = {}
            for name, ids in (("exact", exact), ("hnsw", ann)):
                ranks = evidence_group_ranks(check, distinct_evidence(pop.hits(ids), top_k))
                methods[name] = {"chunk_ids": ids, "evidence_ranks": ranks,
                                 "coverage": sum(rank is not None for rank in ranks) / len(ranks),
                                 "complete": all(rank is not None for rank in ranks)}
            runs.append(methods)
        results.append({"case_id": check.case_id, "as_of": cutoff.isoformat() if cutoff else None,
                        "query_encode_ms": encode_ms, "exact": timing_summary(exact_times),
                        "hnsw": timing_summary(ann_times), "ann_recall_at_k": overlaps,
                        "ann_recall_at_candidate_depth": depth_overlaps, "repeats": runs})
    update = None
    if previous_snapshot is not None:
        old = load_population(corpus, encoder, previous_snapshot)
        start = perf_counter_ns()
        new = load_population(corpus, encoder, pinned)
        reload_ms = elapsed(start)
        index = LocalHNSW(root / "update-population")
        index.add(old, set(old.ids))
        index.check_membership(old)
        start = perf_counter_ns()
        counts = index.update(old, new)
        update_ms = elapsed(start)
        index.check_membership(new)
        update = {"from_snapshot": previous_snapshot, "to_snapshot": pinned, **counts,
                  "exact_full_reload_ms": reload_ms, "chroma_update_ms": update_ms,
                  "chroma_storage_bytes": index_bytes(index.path),
                  "population_fingerprint": new.fingerprint}
    recall = [value for row in results for value in row["ann_recall_at_k"] if value is not None]
    summary = {"mean_ann_recall_at_k": mean(recall) if recall else None,
               "defined_ann_recall_samples": len(recall)}
    for name in ("exact", "hnsw"):
        summary[name] = {
            "first_repeat_complete_cases": sum(row["repeats"][0][name]["complete"] for row in results),
            "mean_first_repeat_evidence_coverage": mean(row["repeats"][0][name]["coverage"] for row in results),
            "median_search_ms": median([sample for row in results for sample in row[name]["samples_ms"]]),
            "p95_search_ms": float(np.percentile(
                [sample for row in results for sample in row[name]["samples_ms"]], 95)),
        }
    return {"split": "development", "snapshot": pinned, "encoder": encoder.key,
            "chroma": version("chromadb"), "numpy": np.__version__, "platform": platform.platform(),
            "python": platform.python_version(), "configuration": HNSW,
            "top_k": top_k, "candidate_k": candidate_k, "repeats": repeats,
            "population_metrics": populations, "update": update, "summary": summary,
            "results": results, "process_peak_rss_bytes": peak_rss_bytes(),
            "memory_method": "process lifetime peak RSS; includes both indexes and model, not isolated",
            "timing_scope": "precomputed query vector and loaded candidate population; not end-to-end",
            "recall_unit": "chunk IDs; relevance uses distinct evidence spans",
            "index_dir": str(root)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("artifacts/bmw-development/corpus.sqlite3"))
    parser.add_argument("--model-cache", type=Path, default=Path("artifacts/models"))
    parser.add_argument("--cases", type=Path, default=Path("data/development-retrieval-checks.jsonl"))
    parser.add_argument("--snapshot", type=int, required=True)
    parser.add_argument("--previous-snapshot", type=int)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--candidate-k", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/ann"))
    args = parser.parse_args()
    checks = load_checks(args.cases)
    if not checks:
        raise ValueError("No development checks")
    run = args.output_dir / f"ann-{uuid4().hex}"
    result = benchmark(Corpus(args.db, read_only=True), checks, MiniLM(args.model_cache),
                       run, snapshot=args.snapshot, top_k=args.top_k, candidate_k=args.candidate_k,
                       repeats=args.repeats, previous_snapshot=args.previous_snapshot)
    output = run / "results.json"
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(output), "summary": result["summary"],
                      "population_metrics": result["population_metrics"], "update": result["update"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
