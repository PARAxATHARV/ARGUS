"""Local-only independent development review preparation and approval import."""
import argparse
import json
from datetime import date
from pathlib import Path

from argus.claim_ledger import digest
from argus.corpus import ACTIVE, Corpus
from argus.frozen_review import validate
from argus.packet_diagnostics import minimal_packet
from argus.verifier import source_for


def load_pending(path):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Expected distinct pending cases")
    for row in rows:
        if (row["split"] != "development" or row["review_status"] != "pending"
                or row["reviewer"] or row["review_note"]):
            raise ValueError("Only unapproved development cases allowed")
    return rows


def eligible_text(corpus, snapshot, day):
    cutoff = day.isoformat() if day else None
    with corpus.connection() as conn:
        rows = conn.execute(ACTIVE + """
            SELECT s.evidence_id, s.anchor, s.text, v.document_id, v.sha256, v.metadata
            FROM spans s JOIN versions v ON v.snapshot=s.version
            JOIN canonical c ON c.snapshot=v.snapshot
            ORDER BY v.document_id, s.anchor, s.evidence_id
        """, (snapshot, cutoff, cutoff)).fetchall()
    result = []
    for row in rows:
        row = dict(row)
        meta = json.loads(row.pop("metadata"))
        row.update({k: meta[k] for k in ("title", "publication_date", "source_url", "source_family")})
        result.append(row)
    return result


def prepare_review(rows, corpus, snapshot):
    cases = []
    gaps = {}
    for row in rows:
        day = date.fromisoformat(row["as_of"]) if row["as_of"] else None
        for atom in row["claims"]:
            if not atom["evidence_sets"]:
                raise ValueError("Missing canonical evidence set")
            for alternative in atom["evidence_sets"]:
                if not alternative:
                    raise ValueError("Empty evidence set")
                for citation in alternative:
                    source_for(corpus, citation, snapshot, day)
        if row["claims"]:
            minimal_packet(row, corpus, snapshot, day)
        elif row["diagnostic_packet"]:
            raise ValueError("Unanswerable case must not have a positive diagnostic packet")
        gap_sha = None
        if row["gaps"]:
            # Entire eligible canonical text, not just top-k or keyword matches.
            spans = eligible_text(corpus, snapshot, day)
            gap = {"case_id": row["id"], "snapshot": snapshot, "as_of": row["as_of"],
                   "question": row["question"], "gaps": row["gaps"],
                   "documents": len({s["document_id"] for s in spans}),
                   "spans": spans}
            gap_sha = digest(gap)
            gaps[row["id"]] = gap
        cases.append({"case": row, "case_sha256": digest(row), "gap_export_sha256": gap_sha})
    packet = {"snapshot": snapshot, "bank_sha256": digest(rows), "cases": cases,
              "limitations": "All eligible canonical extracted text is included for gap cases, not original visual/table content or all real-world facts. Human reviewer must judge scope, evidence sufficiency, aliases, alternative evidence, cutoff and missing facts. This export cannot prove absence automatically."}
    return packet, gaps


def decision_template(packet):
    return {"packet_sha256": digest(packet), "snapshot": packet["snapshot"],
            "reviewer": "", "decisions": [
                {"id": c["case"]["id"], "case_sha256": c["case_sha256"],
                 "gap_export_sha256": c["gap_export_sha256"], "decision": "pending",
                 "review_note": "", "gap_review_note": ""}
                for c in packet["cases"]]}


def apply_decisions(packet, decisions):
    if (decisions["packet_sha256"] != digest(packet)
            or decisions["snapshot"] != packet["snapshot"]):
        raise ValueError("Decision packet identity mismatch")
    reviewer = decisions["reviewer"].strip()
    if not reviewer or reviewer.casefold().startswith("ai:"):
        raise ValueError("Independent human reviewer required")
    by_id = {d["id"]: d for d in decisions["decisions"]}
    if len(by_id) != len(decisions["decisions"]) or set(by_id) != {c["case"]["id"] for c in packet["cases"]}:
        raise ValueError("Review every case exactly once")
    result = []
    for case in packet["cases"]:
        row = case["case"]
        d = by_id[row["id"]]
        if (d["case_sha256"] != case["case_sha256"] or d["gap_export_sha256"] != case["gap_export_sha256"]
                or d["decision"] != "approved" or not d["review_note"].strip()
                or reviewer.casefold() == row["author"].strip().casefold()):
            raise ValueError("Case needs independent approval and reason: " + row["id"])
        note = d["review_note"].strip()
        if row["gaps"]:
            if not d["gap_review_note"].strip():
                raise ValueError("Document corpus-wide gap review: " + row["id"])
            note += "\nGap review: " + d["gap_review_note"].strip()
        result.append({**row, "reviewer": reviewer, "review_status": "approved", "review_note": note})
    return result


def save_json(path, value):
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False, indent=2)
        file.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "finalize"))
    parser.add_argument("--db", type=Path, default=Path("artifacts/bmw-development/corpus.sqlite3"))
    parser.add_argument("--snapshot", type=int, required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    corpus = Corpus(args.db, read_only=True)
    snapshot = corpus.research_snapshot(args.snapshot)
    rows = load_pending(args.bank)
    packet, gaps = prepare_review(rows, corpus, snapshot)
    if args.stage == "prepare":
        args.directory.mkdir(parents=True, exist_ok=False)
        save_json(args.directory / "review-packet.json", packet)
        save_json(args.directory / "decisions.json", decision_template(packet))
        for key, gap in gaps.items():
            save_json(args.directory / ("gap-" + key + ".json"), gap)
        print(json.dumps({"status": "pending_independent_human_review",
                          "snapshot": snapshot, "cases": len(rows),
                          "gap_cases": {k: {"documents": g["documents"], "spans": len(g["spans"])}
                                        for k, g in gaps.items()},
                          "directory": str(args.directory)}, indent=2))
    else:
        if args.output is None:
            parser.error("finalize requires --output")
        saved = json.loads((args.directory / "review-packet.json").read_text())
        if digest(saved) != digest(packet):
            raise ValueError("Review packet differs from canonical reconstruction")
        for key, gap in gaps.items():
            if digest(json.loads((args.directory / ("gap-" + key + ".json")).read_text())) != digest(gap):
                raise ValueError("Gap export changed")
        approved = apply_decisions(packet, json.loads((args.directory / "decisions.json").read_text()))
        summary = validate(approved, corpus, snapshot, set(), minimum=5)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as file:
            for row in approved:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(json.dumps({"status": "review_metadata_and_citations_validated",
                          "output": str(args.output), **summary,
                          "limitations": "Reviewer identity, independence and semantic correctness are attested, not automatically authenticated."}, indent=2))


if __name__ == "__main__":
    main()
