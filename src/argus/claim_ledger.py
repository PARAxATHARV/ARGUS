"""Write-once local claim-assessment records; never a published answer."""
import hashlib
import json
import re
from datetime import date
from pathlib import Path

from argus.verifier import check_claims


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def read_accepted_trace(path: Path):
    raw = path.read_bytes()
    events = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    if (len(events) < 2 or not all(isinstance(e, dict) for e in events)
            or events[0].get("event") != "start"
            or events[-1].get("event") != "result"
            or events[-1].get("reason") != "draft_accepted"
            or any(e.get("event") in {"start", "result"} for e in events[1:-1])):
        raise ValueError("Expected one complete accepted-draft trace")
    draft = {**events[0], "report": events[-1]["report"]}
    return draft, hashlib.sha256(raw).hexdigest()


def build_ledger(result, corpus, judge, *, trace_sha256, verifier):
    run_id = result.get("run_id")
    if not isinstance(run_id, str) or not re.fullmatch(r"[a-f0-9]{32}", run_id):
        raise ValueError("Invalid run ID")
    if not isinstance(trace_sha256, str) or not re.fullmatch(r"[a-f0-9]{64}", trace_sha256):
        raise ValueError("Invalid trace hash")
    if type(result.get("snapshot")) is not int:
        raise ValueError("Expected a pinned corpus snapshot")
    snapshot = corpus.research_snapshot(result["snapshot"])
    as_of = date.fromisoformat(result["as_of"]) if result.get("as_of") else None
    report = result["report"]
    # Reconstruct provenance from the pinned database, rather than trusting
    # caller-provided titles, source dates or URLs.
    evidence = {}
    for ref, citation in report["citations"].items():
        source = corpus.inspect(citation["evidence_id"], snapshot=snapshot, as_of=as_of)
        meta = source["metadata"]
        expected = {"evidence_id": source["evidence_id"], "document_id": source["document_id"],
                    "sha256": source["sha256"], "anchor": source["anchor"],
                    "title": meta["title"], "source_url": meta["source_url"],
                    "publication_date": meta["publication_date"]}
        if any(citation.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Citation {ref} provenance differs from its stored source")
        start, end = citation["span_start"], citation["span_end"]
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(source["text"]):
            raise ValueError(f"Invalid source offsets in citation {ref}")
        text = source["text"][start:end]
        if text != citation["text"]:
            raise ValueError(f"Citation {ref} differs from its stored source passage")
        evidence[ref] = {**expected, "span_start": start, "span_end": end,
                         "text": text, "passage_sha256": hashlib.sha256(text.encode()).hexdigest()}
    assessments = check_claims(result, corpus, judge)
    records = []
    for index, (finding, assessment) in enumerate(zip(report["findings"], assessments, strict=True), 1):
        for item in assessment["passages"]:
            if item["label"] not in {"entailment", "neutral", "contradiction", "input_too_long"}:
                raise ValueError("Unknown verifier label")
        refs = list(dict.fromkeys(finding["references"]))
        identity = {"run_id": run_id, "snapshot": snapshot, "as_of": result.get("as_of"),
                    "trace_sha256": trace_sha256, "ordinal": index,
                    "claim": assessment["claim"], "evidence": [evidence[r] for r in refs]}
        records.append({"claim_id": digest(identity), "claim": assessment["claim"], "references": refs,
                        "assessment": assessment["status"], "passages": assessment["passages"],
                        "publication_status": "withheld_pending_contextual_verification"})
    payload = {"schema": "argus-claim-assessment-v1", "run_id": run_id, "snapshot": snapshot,
               "as_of": result.get("as_of"), "trace_sha256": trace_sha256,
               "draft_sha256": digest(report), "verifier": verifier,
               "status": "assessment_only_not_verified_report",
               "claims": records, "evidence": evidence, "draft_gaps": report["gaps"],
               "limitations": ["Pretrained single-passage NLI is provisional.",
                               "Contextual qualifiers and multi-passage support are not independently verified.",
                               "No claim is authorized for publication by this ledger."]}
    return {**payload, "ledger_sha256": digest(payload)}


def write_ledger(ledger, path: Path):
    # Exclusive creation prevents accidental replacement. The checksum detects
    # accidental alteration; it is not a signature or access-control boundary.
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as file:
        json.dump(ledger, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")


def ledger_checksum_valid(ledger):
    return ledger.get("ledger_sha256") == digest({k: v for k, v in ledger.items() if k != "ledger_sha256"})
