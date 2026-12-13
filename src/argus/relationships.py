"""Immutable versions of source-backed relation assertions and bounded traversal."""

import json
import sqlite3
import unicodedata
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import date

from argus.corpus import ACTIVE, Corpus
from argus.ingestion import stable_id

GRAPH_SCHEMA = """
CREATE TABLE IF NOT EXISTS graph_builds (
    generation INTEGER PRIMARY KEY, source_snapshot INTEGER NOT NULL,
    build_key TEXT UNIQUE NOT NULL, metadata TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS graph_edges (
    generation INTEGER NOT NULL REFERENCES graph_builds(generation),
    assertion_id TEXT NOT NULL, subject TEXT NOT NULL, object TEXT NOT NULL,
    evidence_id TEXT NOT NULL REFERENCES spans(evidence_id),
    start_char INTEGER NOT NULL, end_char INTEGER NOT NULL, detail TEXT NOT NULL,
    PRIMARY KEY (generation, assertion_id)
);
CREATE TABLE IF NOT EXISTS graph_mentions (
    generation INTEGER NOT NULL REFERENCES graph_builds(generation),
    evidence_id TEXT NOT NULL REFERENCES spans(evidence_id),
    start_char INTEGER NOT NULL, end_char INTEGER NOT NULL, label TEXT NOT NULL,
    PRIMARY KEY (generation, evidence_id, start_char, end_char, label)
);
"""


def entity_key(label: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", label).casefold().split()).rstrip(".")


def alias_index(entries: list[dict]) -> dict[str, set[str]]:
    linked: dict[str, set[str]] = defaultdict(set)
    for entry in entries:
        canonical = entry["entity"]
        for label in [canonical, *entry["aliases"]]:
            linked[entity_key(label)].add(canonical)
    return linked


def publish_graph(corpus: Corpus, snapshot: int, key: str, metadata: dict,
                  assertions: list[dict], mentions: list[dict]) -> int:
    with corpus.connection() as conn:
        conn.executescript(GRAPH_SCHEMA)
        conn.execute("BEGIN IMMEDIATE")
        existing = conn.execute("SELECT generation FROM graph_builds WHERE build_key = ?", (key,)).fetchone()
        if existing:
            return existing["generation"]
        generation = conn.execute(
            "INSERT INTO graph_builds (source_snapshot, build_key, metadata) VALUES (?,?,?) RETURNING generation",
            (snapshot, key, json.dumps(metadata, ensure_ascii=False)),
        ).fetchone()["generation"]
        conn.executemany("INSERT INTO graph_edges VALUES (?,?,?,?,?,?,?,?)", [
            (generation, edge["assertion_id"], edge["subject"], edge["object"], edge["evidence_id"],
             edge["start"], edge["end"], json.dumps(edge, ensure_ascii=False)) for edge in assertions
        ])
        conn.executemany("INSERT INTO graph_mentions VALUES (?,?,?,?,?)", [
            (generation, mention["evidence_id"], mention["start"], mention["end"], mention["label"])
            for mention in mentions
        ])
    return generation


def graph_build(corpus: Corpus, *, snapshot: int | None = None, key: str | None = None,
                generation: int | None = None) -> sqlite3.Row | None:
    with corpus.connection() as conn:
        if not conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'graph_builds'").fetchone():
            return None
        return conn.execute(
            "SELECT * FROM graph_builds WHERE (? IS NULL OR source_snapshot = ?) "
            "AND (? IS NULL OR build_key = ?) AND (? IS NULL OR generation = ?) ORDER BY generation DESC LIMIT 1",
            (snapshot, snapshot, key, key, generation, generation),
        ).fetchone()


@dataclass(frozen=True)
class RelationshipIndex:
    corpus: Corpus
    snapshot: int
    generation: int
    aliases: dict[str, set[str]]

    @classmethod
    def open(cls, corpus: Corpus, snapshot: int, generation: int | None = None):
        build = graph_build(corpus, snapshot=snapshot, generation=generation)
        if build is None:
            return None
        return cls(corpus, snapshot, build["generation"], alias_index(json.loads(build["metadata"])["aliases"]))

    def edges(self, as_of: date | None) -> list[dict]:
        day = as_of.isoformat() if as_of else None
        with self.corpus.connection() as conn:
            rows = conn.execute(ACTIVE + """
                SELECT g.detail, s.anchor, v.sha256, v.document_id, v.metadata,
                       substr(s.text, g.start_char + 1, g.end_char - g.start_char) AS excerpt
                FROM graph_edges g JOIN spans s USING (evidence_id)
                JOIN versions v ON v.snapshot = s.version JOIN canonical a ON a.snapshot = s.version
                WHERE g.generation = ? ORDER BY g.subject, g.object, g.assertion_id
            """, (self.snapshot, day, day, self.generation)).fetchall()
        edges = []
        for row in rows:
            assertion = json.loads(row["detail"])
            meta = json.loads(row["metadata"])
            assertion["source"] = {
                "evidence_id": assertion["evidence_id"], "anchor": row["anchor"], "sha256": row["sha256"],
                "document_id": row["document_id"], "title": meta["title"], "source_url": meta["source_url"],
                "publication_date": meta["publication_date"], "text": row["excerpt"],
                "span_start": assertion["start"], "span_end": assertion["end"],
                "chunk_id": stable_id("graph-window", assertion["evidence_id"], assertion["start"], assertion["end"]),
            }
            edges.append(assertion)
        return edges

    def mentions(self, document: str, as_of: date | None = None) -> list[dict]:
        day = as_of.isoformat() if as_of else None
        with self.corpus.connection() as conn:
            rows = conn.execute(ACTIVE + """
                SELECT m.evidence_id, s.anchor, m.label, m.start_char, m.end_char,
                       substr(s.text, m.start_char + 1, m.end_char - m.start_char) AS text
                FROM graph_mentions m JOIN spans s USING (evidence_id)
                JOIN versions v ON v.snapshot = s.version JOIN canonical a ON a.snapshot = s.version
                WHERE m.generation = ? AND v.document_id = ? ORDER BY s.anchor, m.evidence_id, m.start_char
            """, (self.snapshot, day, day, self.generation, document)).fetchall()
        return [dict(row) for row in rows]

    def search(self, seed: str, *, target: str | None = None, depth: int = 2, limit: int = 5,
               as_of: date | None = None) -> dict:
        if not seed.strip() or target is not None and not target.strip():
            raise ValueError("Provide a nonempty entity name.")
        if not 1 <= depth <= 3 or not 1 <= limit <= 5:
            raise ValueError("Graph depth must be 1–3 and limit 1–5.")
        base = {"snapshot": self.snapshot, "generation": self.generation}
        adjacency = defaultdict(list)
        names = {}
        for edge in self.edges(as_of):
            a, b = entity_key(edge["subject"]), entity_key(edge["object"])
            names.setdefault(a, edge["subject"])
            names.setdefault(b, edge["object"])
            adjacency[a].append((b, edge, True))
            adjacency[b].append((a, edge, False))

        resolved = {}
        for role, label in (("seed", seed), ("target", target)):
            if label is None:
                continue
            key = entity_key(label)
            candidates = sorted(self.aliases.get(key, {names.get(key, label)}))
            visible = [item for item in candidates if entity_key(item) in names]
            if len(visible) != 1:
                return {**base, "status": "ambiguous_entity" if visible else "unknown_entity",
                        "entity": label, "candidates": visible, "paths": []}
            resolved[role] = entity_key(visible[0])

        paths = []
        queue = deque([((resolved["seed"],), [])])
        expansions = 0
        while queue and len(paths) < limit and expansions < 128:
            nodes, steps = queue.popleft()
            if steps and (target is None or nodes[-1] == resolved["target"]):
                paths.append({"entities": [names[node] for node in nodes], "steps": steps})
                if target is not None or len(paths) == limit:
                    continue
            if len(steps) >= depth:
                continue
            for neighbor, edge, forward in adjacency[nodes[-1]]:
                if neighbor in nodes:
                    continue
                queue.append(((*nodes, neighbor), [*steps, {
                    "forward": forward if edge.get("directional", True) else None, "assertion": edge,
                }]))
                expansions += 1
                if expansions == 128:
                    break
        return {**base, "status": "found" if paths else "no_path", "paths": paths,
                "expansion_limit_reached": expansions == 128}
