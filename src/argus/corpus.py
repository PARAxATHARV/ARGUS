"""Versioned SQLite storage and scratch BM25 for the local evidence corpus."""

import json
import math
import sqlite3
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Literal

import numpy as np

from argus.embeddings import Encoder, Window
from argus.ingestion import DocumentInput, Span, parse_document, read_document, shingle_set, stable_id, words

SCHEMA = """
CREATE TABLE IF NOT EXISTS versions (
    snapshot INTEGER PRIMARY KEY,
    document_id TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    extraction_key TEXT NOT NULL,
    publication_date TEXT NOT NULL,
    metadata TEXT NOT NULL,
    shingles TEXT NOT NULL,
    duplicate_of INTEGER REFERENCES versions(snapshot)
);
CREATE INDEX IF NOT EXISTS version_document ON versions(document_id, snapshot);
CREATE INDEX IF NOT EXISTS version_content ON versions(sha256, extraction_key, publication_date);
CREATE TABLE IF NOT EXISTS spans (
    evidence_id TEXT PRIMARY KEY,
    version INTEGER NOT NULL REFERENCES versions(snapshot),
    anchor TEXT NOT NULL,
    text TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    evidence_id TEXT NOT NULL REFERENCES spans(evidence_id),
    start_char INTEGER NOT NULL,
    end_char INTEGER NOT NULL,
    token_count INTEGER NOT NULL,
    word_count INTEGER NOT NULL,
    vector BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_evidence ON chunks(evidence_id);
CREATE TABLE IF NOT EXISTS postings (
    term TEXT NOT NULL,
    chunk_id TEXT NOT NULL REFERENCES chunks(chunk_id),
    tf INTEGER NOT NULL,
    PRIMARY KEY (term, chunk_id)
);
CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS topic_predictions (
    version INTEGER NOT NULL REFERENCES versions(snapshot),
    model_key TEXT NOT NULL,
    prediction TEXT NOT NULL,
    PRIMARY KEY (version, model_key)
);
"""

ACTIVE = """
WITH active AS (
    SELECT MAX(snapshot) AS snapshot FROM versions WHERE snapshot <= ?
      AND (? IS NULL OR publication_date <= ?)
    GROUP BY document_id
),
canonical AS (
    SELECT DISTINCT COALESCE(v.duplicate_of, v.snapshot) AS snapshot
    FROM versions v JOIN active a USING (snapshot)
)
"""

CANDIDATES = """
SELECT c.*, substr(s.text, c.start_char + 1, c.end_char - c.start_char) AS excerpt,
       s.anchor, v.document_id, v.sha256, v.metadata
FROM chunks c JOIN spans s USING (evidence_id)
JOIN versions v ON v.snapshot = s.version
JOIN canonical a ON a.snapshot = v.snapshot
"""


@dataclass(frozen=True)
class PreparedSpan:
    span: Span
    evidence_id: str
    windows: list[Window]


def bm25(tf: int, df: int, count: int, length: int, average: float) -> float:
    """Positive smoothed IDF with k1=1.2 and b=0.75."""
    if not tf or not count or not average:
        return 0.0
    identifier = math.log1p((count - df + 0.5) / (df + 0.5))
    normalization = 1.2 * (0.25 + 0.75 * length / average)
    return identifier * tf * 2.2 / (tf + normalization)


class Corpus:
    def __init__(self, path: Path, *, read_only: bool = False):
        self.path = path
        self.read_only = read_only
        if read_only:
            if not path.is_file():
                raise ValueError(f"Corpus database is missing: {path}. Run argus ingest first.")
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as database:
            database.execute("PRAGMA journal_mode = WAL")
            database.executescript(SCHEMA)

    @contextmanager
    def connection(self):
        target = self.path.resolve().as_uri() + "?mode=ro" if self.read_only else self.path
        database = sqlite3.connect(target, timeout=10, uri=self.read_only)
        database.row_factory = sqlite3.Row
        database.execute("PRAGMA foreign_keys = ON")
        try:
            with database:
                yield database
        finally:
            database.close()

    @staticmethod
    def latest(database: sqlite3.Connection) -> int:
        return database.execute("SELECT COALESCE(MAX(snapshot), 0) FROM versions").fetchone()[0]

    def research_snapshot(self, snapshot: int | None) -> int:
        with self.connection() as database:
            head = self.latest(database)
            scope = database.execute("SELECT value FROM settings WHERE key = 'scope'").fetchone()
        if scope is None or scope["value"] != "research":
            raise ValueError("An investigator requires an indexed research corpus.")
        selected = head if snapshot is None else snapshot
        if not 1 <= selected <= head:
            raise ValueError(f"Snapshot must be between 1 and {head}.")
        return selected

    @staticmethod
    def identical(database: sqlite3.Connection, digest: str, extraction: str, publication: str):
        return database.execute(
            "SELECT snapshot, document_id FROM versions WHERE sha256 = ? AND extraction_key = ? "
            "AND publication_date = ? AND duplicate_of IS NULL ORDER BY snapshot LIMIT 1",
            (digest, extraction, publication),
        ).fetchone()

    @staticmethod
    def current(database: sqlite3.Connection, document_id: str):
        return database.execute(
            "SELECT snapshot, sha256, extraction_key, publication_date FROM versions "
            "WHERE document_id = ? ORDER BY snapshot DESC LIMIT 1",
            (document_id,),
        ).fetchone()

    @staticmethod
    def check_encoder(database: sqlite3.Connection, encoder: Encoder) -> None:
        row = database.execute("SELECT value FROM settings WHERE key = 'encoder'").fetchone()
        if row and row["value"] != encoder.key:
            raise ValueError("This database uses a different embedding configuration")

    @staticmethod
    def check_scope(database: sqlite3.Connection, entry: DocumentInput) -> None:
        scope = "fixture" if entry.split == "fixture" else "research"
        row = database.execute("SELECT value FROM settings WHERE key = 'scope'").fetchone()
        if row and row["value"] != scope:
            raise ValueError("Use separate databases for fictional fixtures and research sources")

    def ingest(self, entry: DocumentInput, encoder: Encoder, *, topic_classifier=None) -> dict:
        data, digest = read_document(entry)
        extraction_options = ("phase1-v1", entry.format, entry.html_selector, entry.csv_key)
        if entry.pdf_regions is not None:
            extraction_options += (sorted(entry.pdf_regions.items()),)
        if entry.html_exclude_selector:
            extraction_options += (entry.html_exclude_selector,)
        extraction = stable_id(*extraction_options)
        publication = entry.publication_date.isoformat()
        identity = (digest, extraction, publication)
        with self.connection() as database:
            self.check_encoder(database, encoder)
            self.check_scope(database, entry)
            current = self.current(database, entry.document_id)
            if current and tuple(current)[1:] == identity:
                if topic_classifier is None or database.execute(
                    "SELECT 1 FROM topic_predictions WHERE version=? AND model_key=?",
                    (current["snapshot"], topic_classifier.key),
                ).fetchone():
                    return {"status": "unchanged", "document_id": entry.document_id, "snapshot": self.latest(database)}
            duplicate = self.identical(database, *identity)

        prepared: list[PreparedSpan] = []
        vectors: np.ndarray | None = None
        signatures: set[str] = set()
        prediction = None
        spans = parse_document(entry, data) if duplicate is None or topic_classifier is not None else []
        if topic_classifier is not None:
            prediction = topic_classifier.predict("\n".join(span.text for span in spans))
        if duplicate is None:
            signatures = shingle_set(spans)
            prepared = [
                PreparedSpan(
                    span, stable_id(entry.document_id, *identity, span.anchor), encoder.windows(span.text)
                )
                for span in spans
            ]
            inputs = [
                item.span.text[window.start : window.end]
                for item in prepared for window in item.windows
            ]
            if not inputs:
                raise ValueError(f"{entry.document_id}: no indexable evidence windows")
            vectors = np.asarray(encoder.encode(inputs), dtype="<f4")
            if vectors.ndim != 2 or not vectors.shape[1] or len(vectors) != len(inputs):
                raise ValueError("Unexpected embedding dimensions")
            if not np.isfinite(vectors).all() or not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-4):
                raise ValueError("Embeddings must be finite unit vectors")

        # All expensive parsing and inference precede the publication transaction.
        with self.connection() as database:
            database.execute("BEGIN IMMEDIATE")
            self.check_encoder(database, encoder)
            self.check_scope(database, entry)
            scope = "fixture" if entry.split == "fixture" else "research"
            database.execute("INSERT OR IGNORE INTO settings VALUES ('scope', ?)", (scope,))
            current = self.current(database, entry.document_id)
            if current and tuple(current)[1:] == identity:
                if prediction is not None:
                    self.store_topic(database, current["snapshot"], prediction)
                return {"status": "unchanged", "document_id": entry.document_id, "snapshot": self.latest(database)}
            duplicate = self.identical(database, *identity)
            near = [] if duplicate else self.near_duplicates(database, entry, signatures)
            metadata = entry.model_dump_json(exclude={"path"})
            inserted = database.execute(
                "INSERT INTO versions(document_id, sha256, extraction_key, publication_date, metadata, shingles, "
                "duplicate_of) VALUES(?,?,?,?,?,?,?)",
                (entry.document_id, *identity, metadata, json.dumps(sorted(signatures)),
                 duplicate["snapshot"] if duplicate else None),
            )
            snapshot = inserted.lastrowid
            if prediction is not None:
                self.store_topic(database, snapshot, prediction)
            if duplicate:
                return {"status": "duplicate", "document_id": entry.document_id, "snapshot": snapshot,
                        "canonical_document_id": duplicate["document_id"]}
            assert vectors is not None
            dimension = str(vectors.shape[1])
            database.execute("INSERT OR IGNORE INTO settings VALUES ('encoder', ?)", (encoder.key,))
            database.execute("INSERT OR IGNORE INTO settings VALUES ('dimension', ?)", (dimension,))
            stored_dimension = database.execute("SELECT value FROM settings WHERE key = 'dimension'").fetchone()[0]
            if dimension != stored_dimension:
                raise ValueError("Embedding dimension changed")
            self.publish_spans(database, snapshot, prepared, vectors)
            return {"status": "indexed", "document_id": entry.document_id, "snapshot": snapshot,
                    "chunks": len(vectors), "near_duplicates": near}

    @staticmethod
    def store_topic(database, version: int, prediction: dict):
        database.execute("INSERT OR IGNORE INTO topic_predictions VALUES (?,?,?)",
                         (version, prediction["model_key"], json.dumps(prediction, sort_keys=True)))

    @staticmethod
    def near_duplicates(database: sqlite3.Connection, entry: DocumentInput, shingles: set[str]) -> list[dict]:
        rows = database.execute(
            ACTIVE + "SELECT document_id, shingles FROM versions v JOIN canonical a USING (snapshot)",
            (Corpus.latest(database), None, None),
        )
        matches = []
        for row in rows:
            if row["document_id"] == entry.document_id:
                continue
            other = set(json.loads(row["shingles"]))
            similarity = len(shingles & other) / len(shingles | other) if shingles or other else 0
            if similarity >= 0.85:
                matches.append({"document_id": row["document_id"], "jaccard": round(similarity, 4)})
        return sorted(matches, key=lambda match: (-match["jaccard"], match["document_id"]))

    @staticmethod
    def publish_spans(database, snapshot: int, prepared: list[PreparedSpan], vectors: np.ndarray):
        embeddings = iter(vectors)
        for item in prepared:
            database.execute(
                "INSERT INTO spans VALUES (?,?,?,?)", (item.evidence_id, snapshot, item.span.anchor, item.span.text)
            )
            for window in item.windows:
                chunk_id = stable_id(item.evidence_id, window.start, window.end)
                terms = Counter(words(item.span.text[window.start : window.end]))
                database.execute(
                    "INSERT INTO chunks VALUES (?,?,?,?,?,?,?)",
                    (chunk_id, item.evidence_id, window.start, window.end, window.tokens,
                     terms.total(), next(embeddings).tobytes()),
                )
                database.executemany(
                    "INSERT INTO postings VALUES (?,?,?)",
                    ((term, chunk_id, frequency) for term, frequency in terms.items()),
                )

    def inspect(self, evidence_id: str, *, snapshot: int | None = None, as_of: date | None = None) -> dict:
        select = ("SELECT evidence_id, anchor, text, document_id, sha256, metadata "
                  "FROM spans JOIN versions ON snapshot = version ")
        params = ()
        if snapshot is not None:
            day = as_of.isoformat() if as_of else None
            select = ACTIVE + select + "JOIN canonical USING (snapshot) "
            params = (snapshot, day, day)
        with self.connection() as database:
            row = database.execute(select + "WHERE evidence_id = ?", (*params, evidence_id)).fetchone()
            if row is None:
                raise ValueError(f"Unknown evidence ID: {evidence_id}")
            result = dict(row)
            result["metadata"] = json.loads(result["metadata"])
            return result

    def retrieve(
        self, question: str, strategy: Literal["bm25", "dense"], *, encoder: Encoder | None = None,
        top_k: int = 5, snapshot: int | None = None, as_of: date | None = None,
        source_format: Literal["pdf", "html", "csv"] | None = None,
        document_id: str | None = None,
    ) -> dict:
        if source_format not in (None, "pdf", "html", "csv"):
            raise ValueError("Unsupported source format")
        if not question.strip() or not 1 <= top_k <= 100:
            raise ValueError("Provide a nonempty question and top-k between 1 and 100")
        if strategy not in ("bm25", "dense"):
            raise ValueError(f"Unknown strategy: {strategy}")
        day = as_of.isoformat() if as_of else None
        with self.connection() as database:
            database.execute("BEGIN")
            head = self.latest(database)
            pinned = head if snapshot is None else snapshot
            if not 0 <= pinned <= head:
                raise ValueError(f"Snapshot must be between 0 and {head}")
            params = (pinned, day, day)
            rows = {row["chunk_id"]: row for row in database.execute(ACTIVE + CANDIDATES, params)}
            if source_format is not None:
                rows = {key: row for key, row in rows.items()
                        if json.loads(row["metadata"])["format"] == source_format}
            if document_id is not None:
                rows = {key: row for key, row in rows.items() if row["document_id"] == document_id}
            if strategy == "dense":
                if encoder is None:
                    raise ValueError("Dense retrieval requires the configured encoder")
                self.check_encoder(database, encoder)
                scores = self.dense_scores(question, encoder, rows)
            else:
                scores = self.lexical_scores(database, question, rows, params)
        ranked = sorted(scores, key=lambda item: (-scores[item], item))[:top_k]
        hits = []
        for rank, chunk_id in enumerate(ranked, start=1):
            row = rows[chunk_id]
            metadata = json.loads(row["metadata"])
            hits.append({
                "rank": rank, "score": scores[chunk_id], "chunk_id": chunk_id,
                "evidence_id": row["evidence_id"], "anchor": row["anchor"], "sha256": row["sha256"],
                "document_id": row["document_id"], "title": metadata["title"], "source_url": metadata["source_url"],
                "publication_date": metadata["publication_date"],
                "span_start": row["start_char"], "span_end": row["end_char"],
                "text": row["excerpt"],
            })
        return {"strategy": strategy, "snapshot": pinned, "hits": hits}

    @staticmethod
    def lexical_scores(database, question: str, rows: dict, params: tuple) -> dict[str, float]:
        if not rows:
            return {}
        scores: dict[str, float] = {}
        average = sum(row["word_count"] for row in rows.values()) / len(rows)
        for term in sorted(set(words(question))):
            postings = database.execute(
                ACTIVE + "SELECT p.chunk_id, p.tf FROM postings p JOIN chunks c USING (chunk_id) "
                "JOIN spans s USING (evidence_id) JOIN canonical a ON a.snapshot = s.version WHERE term = ?",
                (*params, term),
            ).fetchall()
            # A scoped query has its own eligible population and document frequencies.
            postings = [hit for hit in postings if hit["chunk_id"] in rows]
            for hit in postings:
                chunk_id = hit["chunk_id"]
                weight = bm25(hit["tf"], len(postings), len(rows), rows[chunk_id]["word_count"], average)
                scores[chunk_id] = scores.get(chunk_id, 0.0) + weight
        return scores

    @staticmethod
    def dense_scores(question: str, encoder: Encoder, rows: dict) -> dict[str, float]:
        if not rows:
            return {}
        query = encoder.encode([question])[0]
        matrix = np.stack([np.frombuffer(row["vector"], dtype="<f4") for row in rows.values()])
        return {key: float(score) for key, score in zip(rows, matrix @ query, strict=True)}
