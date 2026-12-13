"""Read-only development audit of a full corpus and a removal control."""
import argparse
import hashlib
import json
from pathlib import Path

from argus.corpus import ACTIVE, CANDIDATES, Corpus


def inventory(corpus: Corpus, snapshot: int):
    pinned = corpus.research_snapshot(snapshot)
    with corpus.connection() as conn:
        conn.execute("BEGIN")
        active = conn.execute(
            ACTIVE + "SELECT v.document_id, v.sha256, v.extraction_key, v.publication_date "
            "FROM versions v JOIN active a USING (snapshot)", (pinned, None, None)
        )
        docs = {r["document_id"]: (r["sha256"], r["extraction_key"], r["publication_date"]) for r in active}
        settings = {r["key"]: r["value"] for r in conn.execute(
            "SELECT key,value FROM settings WHERE key IN ('encoder','scope')")}
        chunks = {}
        for r in conn.execute(ACTIVE + CANDIDATES, (pinned, None, None)):
            chunks[r["chunk_id"]] = {
                "document_id": r["document_id"],
                "evidence_id": r["evidence_id"], "anchor": r["anchor"],
                "text_sha256": hashlib.sha256(r["excerpt"].encode()).hexdigest(),
                "vector_sha256": hashlib.sha256(r["vector"]).hexdigest(),
            }
    return docs, settings, chunks


def audit(full, full_snapshot, control, control_snapshot, excluded):
    a, sa, ca = inventory(full, full_snapshot)
    b, sb, cb = inventory(control, control_snapshot)
    removed = sorted(a.keys() - b.keys())
    added = sorted(b.keys() - a.keys())
    changed = sorted(k for k in a.keys() & b.keys() if a[k] != b[k])
    retained = set(a) - set(excluded)
    expected = {k: v for k, v in ca.items() if v["document_id"] in retained}
    missing_chunks = sorted(expected.keys() - cb.keys())
    extra_chunks = sorted(cb.keys() - expected.keys())
    changed_text = sorted(k for k in expected.keys() & cb.keys()
                          if any(expected[k][f] != cb[k][f]
                                 for f in ("document_id", "evidence_id", "anchor", "text_sha256")))
    changed_vectors = sorted(k for k in expected.keys() & cb.keys()
                             if expected[k]["vector_sha256"] != cb[k]["vector_sha256"])
    matches = (removed == sorted(set(excluded)) and not added and not changed
               and sa == sb and not missing_chunks and not extra_chunks and not changed_text)
    return {
        "full_snapshot": full_snapshot, "control_snapshot": control_snapshot,
        "full_documents": len(a), "control_documents": len(b),
        "full_chunks": len(ca), "control_chunks": len(cb),
        "removed_documents": removed, "unexpected_documents": added, "changed_documents": changed,
        "embedding_settings_match": sa == sb, "missing_retained_chunks": missing_chunks,
        "unexpected_chunks": extra_chunks, "changed_retained_text": changed_text,
        "changed_vector_bytes": changed_vectors,
        "content_control_matches": matches,
        "byte_identical_vectors": not changed_vectors and not missing_chunks and not extra_chunks,
        "semantic_equivalence_review": "not performed; inspect remaining evidence separately",
        "note": "Canonical duplicate aliases can change chunk ownership; report differences rather than silently accepting them.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-db", type=Path, default=Path("artifacts/bmw-development/corpus.sqlite3"))
    parser.add_argument("--full-snapshot", type=int, required=True)
    parser.add_argument("--control-db", type=Path, required=True)
    parser.add_argument("--control-snapshot", type=int, required=True)
    parser.add_argument("--exclude", action="append", required=True)
    args = parser.parse_args()
    result = audit(Corpus(args.full_db, read_only=True), args.full_snapshot,
                   Corpus(args.control_db, read_only=True), args.control_snapshot, args.exclude)
    print(json.dumps(result, indent=2))
    return 0 if result["content_control_matches"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
