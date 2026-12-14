"""Acquire public development sources and prepare local, unapproved review packets."""
import argparse
import hashlib
import json
import re
from datetime import date
from pathlib import Path
from urllib.request import Request, urlopen

from argus.claim_ledger import write_ledger
from argus.corpus import ACTIVE, Corpus
from argus.ingestion import DocumentInput, MAX_BYTES, parse_document, read_document
from argus.verifier import source_for

CATALOG = Path("data/fresh-development-sources.json")
QUESTIONS = Path("data/fresh-development-questions.json")
ROOT = Path("artifacts/bmw-development/fresh-01")


def normalized(value):
    return " ".join(value.casefold().split())


def metadata(row):
    return {k: v for k, v in row.items() if k not in
            {"markers", "alternatives", "accept", "accept_language", "endpoint_label", "catalog_url"}}


def endpoint_candidates(row):
    """Known original-release endpoints only; preserve the primary descriptor."""
    primary = {k: v for k, v in row.items() if k != "alternatives"}
    yield primary
    allowed = {"label", "source_url", "format", "accept", "accept_language",
               "html_selector", "html_exclude_selector", "issuer", "limitations"}
    for alternative in row.get("alternatives", []):
        if set(alternative) - allowed or not alternative.get("label") or not alternative.get("source_url"):
            raise ValueError("Invalid acquisition endpoint descriptor")
        candidate = {**primary, **{k: v for k, v in alternative.items() if k != "label"}}
        if candidate["format"] != primary["format"]:
            for key in ("html_selector", "html_exclude_selector", "pdf_regions", "csv_key"):
                if key not in alternative:
                    candidate.pop(key, None)
        candidate["endpoint_label"] = alternative["label"]
        candidate["catalog_url"] = primary["source_url"]
        candidate["limitations"] = (candidate.get("limitations", "") + " Acquisition edition: "
                                    + alternative["label"] + ". Original catalog URL: "
                                    + primary["source_url"] + ".")
        yield candidate


def load_catalog(path):
    rows = json.loads(path.read_text())
    ids = set()
    for row in rows:
        candidates = list(endpoint_candidates(row))
        for candidate in candidates:
            DocumentInput.model_validate({**metadata(candidate), "path": "placeholder", "retrieved_date": date.today()})
            if not candidate["source_url"].startswith("https://"):
                raise ValueError("Acquisition endpoints must use HTTPS")
        entry = DocumentInput.model_validate({**metadata(row), "path": "placeholder", "retrieved_date": date.today()})
        if entry.split != "development" or entry.document_id in ids or not row["markers"]:
            raise ValueError("Catalog needs unique development sources and content checks")
        ids.add(entry.document_id)
    return rows


def inspect_bytes(row, raw, retrieved):
    entry = DocumentInput.model_validate({**metadata(row), "path": raw, "retrieved_date": retrieved})
    data, sha = read_document(entry)
    spans = parse_document(entry, data)
    text = normalized("\n".join(s.text for s in spans))
    missing = [m for m in row["markers"] if normalized(m) not in text]
    if missing:
        raise ValueError("Expected content absent: " + ", ".join(missing))
    return entry.model_copy(update={"expected_sha256": sha}), spans


def acquire_candidate(row, raw, args):
    receipt = raw.with_suffix(raw.suffix + ".receipt.json")
    if not raw.exists():
        if receipt.exists():
            raise ValueError("Receipt exists without original bytes; preserve it for audit")
        if args.local_only:
            raise ValueError("No locally saved file at " + str(raw))
        headers = {"User-Agent": "ARGUS academic source retrieval",
                   "Accept": row.get("accept", "text/html, application/xhtml+xml")}
        if row.get("accept_language"):
            headers["Accept-Language"] = row["accept_language"]
        request = Request(row["source_url"], headers=headers)
        with urlopen(request, timeout=30) as response:
            data = response.read(MAX_BYTES + 1)
            final_url = response.geturl()
            content_type = response.headers.get("Content-Type", "")
        if not data or len(data) > MAX_BYTES:
            raise ValueError("Invalid source size")
        with raw.open("xb") as file:
            file.write(data)
        write_ledger({"retrieved_date": date.today().isoformat(),
                      "source_url": row["source_url"], "final_url": final_url,
                      "content_type": content_type,
                      "catalog_url": row.get("catalog_url", row["source_url"]),
                      "endpoint_label": row.get("endpoint_label", "primary"),
                      "sha256": hashlib.sha256(data).hexdigest()}, receipt)
    if receipt.exists():
        record = json.loads(receipt.read_text())
        if (record["source_url"] != row["source_url"] or
                record["sha256"] != hashlib.sha256(raw.read_bytes()).hexdigest()):
            raise ValueError("Saved source differs from acquisition receipt")
        retrieved = date.fromisoformat(record["retrieved_date"])
    else:
        if args.manual_retrieved_date is None:
            raise ValueError("Manually saved source needs actual --manual-retrieved-date")
        retrieved = args.manual_retrieved_date
    return inspect_bytes(row, raw, retrieved)


def prepare(args):
    rows = load_catalog(args.catalog)
    args.root.mkdir(parents=True, exist_ok=True)
    (args.root / "raw").mkdir(exist_ok=True)
    preview_path = args.root / "parsed-review.json"
    manifest_path = args.root / "manifest.jsonl"
    if preview_path.exists() or manifest_path.exists():
        raise ValueError("Use a new staging directory; never replace a staged manifest")
    manifest, previews, failures = [], [], []
    for row in rows:
        name = row["document_id"]
        attempts = []
        for index, candidate in enumerate(endpoint_candidates(row)):
            suffix = "" if index == 0 else f".alt-{index}"
            raw = args.root / "raw" / (name + suffix + "." + candidate["format"])
            try:
                entry, spans = acquire_candidate(candidate, raw, args)
                manifest.append(entry.model_copy(update={"path": raw.relative_to(args.root)}).model_dump(mode="json", exclude_none=True))
                previews.append({"document_id": name, "source_family": entry.source_family,
                                 "sha256": entry.expected_sha256, "source_url": str(entry.source_url),
                                 "endpoint_label": candidate.get("endpoint_label", "primary"),
                                 "previous_attempts": attempts,
                                 "spans": [{"anchor": span.anchor, "text": span.text} for span in spans]})
                print(json.dumps({"document_id": name, "status": "parsed_pending_review",
                                  "sha256": entry.expected_sha256, "spans": len(spans),
                                  "endpoint": candidate.get("endpoint_label", "primary"),
                                  "source_url": str(entry.source_url), "path": str(raw)}), flush=True)
                break
            except Exception as exc:
                attempt = {"document_id": name, "error": str(exc), "url": candidate["source_url"],
                           "local_path": str(raw), "endpoint": candidate.get("endpoint_label", "primary")}
                attempts.append(attempt)
                print(json.dumps(attempt), flush=True)
        else:
            failures.append({"document_id": name, "attempts": attempts})
    if failures:
        print(json.dumps({"status": "incomplete_no_manifest_created", "failures": failures}, indent=2))
        return 1
    # Keep both the original bytes and parsed preview. No implicit ingestion.
    write_ledger(previews, preview_path)
    with manifest_path.open("x", encoding="utf-8") as file:
        for entry in manifest:
            file.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(json.dumps({"status": "prepared_pending_source_review", "documents": len(manifest),
                      "manifest": str(manifest_path), "preview": str(preview_path)}, indent=2))
    return 0


def eligible_sources(corpus, snapshot, day, document):
    cutoff = day.isoformat() if day else None
    with corpus.connection() as db:
        ids = [r[0] for r in db.execute(ACTIVE + """
            SELECT s.evidence_id FROM spans s
            JOIN versions v ON v.snapshot=s.version
            JOIN canonical c ON c.snapshot=v.snapshot
            WHERE v.document_id=? ORDER BY s.anchor, s.evidence_id
        """, (snapshot, cutoff, cutoff, document))]
    return [corpus.inspect(i, snapshot=snapshot, as_of=day) for i in ids]


def suggest_spans(sources, terms):
    """Match literal terms only, retaining actual source offsets; not semantic approval."""
    options = []
    for source in sources:
        text = source["text"]
        matches = []
        for term in terms:
            pattern = r"\s+".join(re.escape(part) for part in term.split())
            found = re.search(pattern, text, flags=re.IGNORECASE)
            if found is None:
                break
            matches.append(found)
        if len(matches) != len(terms):
            continue
        left = max(0, min(m.start() for m in matches) - 200)
        right = min(len(text), max(m.end() for m in matches) + 200)
        # Exact source text, no normalization in the citation. Reject overly
        # broad matches instead of pretending they are a minimal excerpt.
        if right - left > 1800:
            continue
        options.append({**{k: source[k] for k in ("evidence_id", "document_id", "sha256", "anchor")},
                        **{k: source["metadata"][k] for k in ("title", "source_url", "publication_date")},
                        "span_start": left, "span_end": right, "text": text[left:right]})
    return options


def review_pack(args):
    corpus = Corpus(args.db, read_only=True)
    snapshot = corpus.research_snapshot(args.snapshot)
    rows = json.loads(args.questions.read_text())
    pending, notes = [], []
    for original in rows:
        row = dict(original)
        if row.get("split") != "development" or row["review_status"] != "pending":
            raise ValueError("Expected pending development questions")
        day = date.fromisoformat(row["as_of"]) if row["as_of"] else None
        row["claims"] = []
        row["diagnostic_packet"] = []
        for atom in original["claims"]:
            alternatives = []
            for group in atom["source_hints"]:
                selected = []
                for hint in group:
                    sources = eligible_sources(corpus, snapshot, day, hint["document"])
                    choices = suggest_spans(sources, hint["terms"])
                    if len(choices) != 1:
                        notes.append({"case": row["id"], "atom": atom["atom_id"], "hint": hint,
                                      "matching_spans": len(choices), "choices": choices})
                        break
                    citation = choices[0]
                    source_for(corpus, citation, snapshot, day)
                    selected.append(citation)
                if len(selected) == len(group):
                    alternatives.append(selected)
            row["claims"].append({"atom_id": atom["atom_id"], "claim": atom["claim"],
                                  "evidence_sets": alternatives})
        pending.append(row)
    if args.output.exists() or args.output.with_suffix(".notes.json").exists():
        raise ValueError("Choose a new review packet filename")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        for row in pending:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_ledger(notes, args.output.with_suffix(".notes.json"))
    print(json.dumps({"status": "pending_human_review_not_frozen", "snapshot": snapshot,
                      "questions": len(pending), "unresolved_hints": len(notes),
                      "missing_atom_evidence_sets": sum(not a["evidence_sets"] for r in pending for a in r["claims"]),
                      "output": str(args.output)}, indent=2))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "review-pack"))
    parser.add_argument("--catalog", type=Path, default=CATALOG)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--local-only", action="store_true")
    parser.add_argument("--manual-retrieved-date", type=date.fromisoformat)
    parser.add_argument("--questions", type=Path, default=QUESTIONS)
    parser.add_argument("--db", type=Path, default=Path("artifacts/bmw-development/corpus.sqlite3"))
    parser.add_argument("--snapshot", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.stage == "prepare":
        return prepare(args)
    if args.snapshot is None or args.output is None:
        parser.error("review-pack requires explicit --snapshot and --output")
    return review_pack(args)


if __name__ == "__main__":
    raise SystemExit(main())
