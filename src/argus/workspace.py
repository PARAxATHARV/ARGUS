"""Local Streamlit workspace helpers; no Streamlit import or model downloads."""
import hashlib
import json
from pathlib import Path

from argus.corpus import ACTIVE
from argus.ingestion import DocumentInput, MAX_BYTES


def document_rows(corpus, snapshot, day=None):
    cutoff = day.isoformat() if day else None
    with corpus.connection() as conn:
        rows = conn.execute(ACTIVE + """
            SELECT v.snapshot, v.document_id, v.sha256, v.metadata,
                   (SELECT COUNT(*) FROM spans s WHERE s.version=v.snapshot) AS spans,
                   (SELECT COUNT(*) FROM chunks c JOIN spans s USING(evidence_id)
                    WHERE s.version=v.snapshot) AS windows
            FROM versions v JOIN canonical c ON c.snapshot=v.snapshot
            ORDER BY v.document_id
        """, (snapshot, cutoff, cutoff)).fetchall()
    result = []
    for row in rows:
        record = dict(row)
        meta = json.loads(record.pop("metadata"))
        result.append({**record, **meta})
    return result


def document_spans(corpus, snapshot, document_id, day=None):
    cutoff = day.isoformat() if day else None
    with corpus.connection() as conn:
        rows = conn.execute(ACTIVE + """
            SELECT s.evidence_id, s.anchor, length(s.text) AS characters
            FROM spans s JOIN versions v ON v.snapshot=s.version
            JOIN canonical c ON c.snapshot=v.snapshot WHERE v.document_id=?
            ORDER BY s.anchor, s.evidence_id
        """, (snapshot, cutoff, cutoff, document_id)).fetchall()
    return [dict(row) for row in rows]


def store_upload(data: bytes, metadata: dict, root: Path) -> DocumentInput:
    if not 0 < len(data) <= MAX_BYTES:
        raise ValueError("Upload must be between 1 byte and 32 MiB")
    sha = hashlib.sha256(data).hexdigest()
    # Validate all user metadata before writing. Never use an uploaded filename as a path.
    entry = DocumentInput.model_validate({**metadata, "path": root / sha,
                                          "expected_sha256": sha, "split": "development"})
    path = root / (sha + "." + entry.format)
    entry = entry.model_copy(update={"path": path})
    root.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("xb") as out:
            out.write(data)
    except FileExistsError:
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError("Existing upload bytes do not match content address")
    return entry
