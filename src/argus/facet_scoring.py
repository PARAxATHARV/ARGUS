"""Development facet scoring with explicit human semantic judgments; never called by the agent."""
import argparse
import json
from datetime import date
from pathlib import Path

from argus.claim_ledger import digest, write_ledger
from argus.corpus import Corpus
from argus.verifier import source_for


def covers(candidate, required):
    return all(candidate[k] == required[k] for k in ("evidence_id", "document_id", "sha256", "anchor")) and (
        candidate["span_start"] <= required["span_start"] < required["span_end"] <= candidate["span_end"]
    )


def set_coverage(alternatives, candidates):
    if not alternatives or any(not group for group in alternatives):
        raise ValueError("Expected nonempty alternative evidence sets")
    return max(sum(any(covers(c, r) for c in candidates) for r in group) / len(group) for group in alternatives)


def rate(numerator, denominator):
    return {"numerator": numerator, "denominator": denominator,
            "value": numerator / denominator if denominator else None}


def score_case(gold, output, grade, corpus):
    if grade["output_sha256"] != digest(output) or grade["case_id"] != gold["id"]:
        raise ValueError("Grade does not bind to this output and case")
    if output["question"] != gold["question"] or output.get("as_of") != gold["as_of"]:
        raise ValueError("Question or cutoff mismatch")
    if not grade["reviewer"].strip() or grade["reviewer"].casefold().startswith("ai:") or not grade["review_note"].strip():
        raise ValueError("Documented human grading required")
    snapshot = corpus.research_snapshot(output["snapshot"])
    day = date.fromisoformat(gold["as_of"]) if gold["as_of"] else None
    report = output.get("report") or {}
    checked = report.get("schema") == "argus-checked-report-v1"
    if checked:
        # Diagnostic scoring of candidate comprehension, distinct from released facts.
        findings = report["provisional_claims"]
        citations = report["cited_evidence"]
    else:
        findings = report.get("findings", [])
        citations = report.get("citations", {})
    for c in citations.values():
        source_for(corpus, c, snapshot, day)
    atoms = {a["atom_id"]: a for a in gold["claims"]}
    if len(atoms) != len(gold["claims"]):
        raise ValueError("Duplicate gold atom ID")
    for a in atoms.values():
        for alt in a["evidence_sets"]:
            for c in alt:
                source_for(corpus, c, snapshot, day)
    by_index = {g["index"]: g for g in grade["emitted"]}
    if len(by_index) != len(grade["emitted"]) or set(by_index) != set(range(len(findings))):
        raise ValueError("Grade every emitted finding exactly once")
    correct = set()
    sufficient = set()
    invalid = 0
    supported_count = 0
    rows = []
    for index, finding in enumerate(findings):
        g = by_index[index]
        if g["judgment"] not in ("correct", "incorrect", "unsupported"):
            raise ValueError("Unknown semantic judgment")
        keys = g["atom_ids"]
        if len(set(keys)) != len(keys) or not set(keys) <= atoms.keys():
            raise ValueError("Unknown or duplicate atom link")
        refs = finding["references"]
        if not set(refs) <= citations.keys():
            raise ValueError("Unresolved citation")
        # A correct extra claim can be recorded with no expected-atom link.
        if g["judgment"] == "correct":
            supported_count += 1
            correct.update(keys)
            for key in keys:
                if set_coverage(atoms[key]["evidence_sets"], [citations[r] for r in refs]) == 1 and g["semantic_citation_support"] is True:
                    sufficient.add(key)
        else:
            invalid += 1
        rows.append({"index": index, "judgment": g["judgment"], "atom_ids": keys,
                     "semantic_citation_support": g["semantic_citation_support"]})
    stages = retrieval_stages(output, corpus, snapshot, day)
    stages["cited"] = list(citations.values())
    return {"retrieval_stages": stage_scores(list(atoms.values()), stages),
            "case_id": gold["id"], "scope": "provisional_candidates" if checked else "draft",
            "required_facets_correct_and_sufficiently_cited": rate(len(sufficient), len(atoms)),
            "factual_recall": rate(len(correct), len(atoms)),
            "factual_precision": rate(supported_count, len(findings)),
            "incorrect_or_unsupported_rate": rate(invalid, len(findings)),
            "citation_set_coverage": rate(sum(set_coverage(a["evidence_sets"], list(citations.values()))
                                              for a in atoms.values()), len(atoms)),
            "released_facts": len(report.get("supported_facts", [])) if checked else None,
            "reason": output["reason"], "judgments": rows}


def retrieval_stages(output, corpus, snapshot, day):
    """Reconstruct exact eligible spans; missing telemetry is unknown, not zero."""
    stages = {"candidate": [], "reranked": [], "returned": []}
    available = {"candidate": True, "reranked": True, "returned": True}
    seen_refs = {}
    def canonical(hit):
        source = corpus.inspect(hit["evidence_id"], snapshot=snapshot, as_of=day)
        if hit.get("document_id", source["document_id"]) != source["document_id"]:
            raise ValueError("Trace document mismatch")
        start, end = hit["span_start"], hit["span_end"]
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(source["text"]):
            raise ValueError("Trace offsets invalid")
        return {**{k: source[k] for k in ("evidence_id", "document_id", "sha256", "anchor")},
                **{k: source["metadata"][k] for k in ("title", "source_url", "publication_date")},
                "span_start": start, "span_end": end, "text": source["text"][start:end]}
    for event in output.get("events", []):
        if event["event"] == "search":
            diag = event.get("diagnostics", {})
            for stage, key in (("candidate", "candidate_spans"), ("reranked", "reranked_spans")):
                if key not in diag:
                    available[stage] = False
                else:
                    stages[stage].extend(canonical(h) for h in diag[key])
            for hit in event["hits"]:
                citation = canonical(hit)
                ref = hit["reference"]
                if ref in seen_refs and seen_refs[ref] != citation["evidence_id"]:
                    raise ValueError("Run reference changed source")
                seen_refs[ref] = citation["evidence_id"]
                stages["returned"].append(citation)
        elif event["event"] == "read":
            if seen_refs.get(event["reference"]) != event["evidence_id"]:
                raise ValueError("Read of unobserved evidence")
            stages["returned"].append(canonical({"evidence_id": event["evidence_id"],
                                                "span_start": event["start"], "span_end": event["end"]}))
        elif event["event"] == "graph_search":
            for stage in available:
                available[stage] = False
    if "events" not in output:
        available = {stage: False for stage in stages}
    return {stage: spans if available[stage] else None for stage, spans in stages.items()}


def stage_scores(atoms, stages):
    result = {}
    for stage, spans in stages.items():
        if spans is None:
            result[stage] = None
            continue
        values = [set_coverage(atom["evidence_sets"], spans) for atom in atoms]
        result[stage] = {"coverage": rate(sum(values), len(values)),
                         "complete_atoms": rate(sum(v == 1 for v in values), len(values)),
                         "per_atom": {a["atom_id"]: value for a, value in zip(atoms, values, strict=True)}}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--grade", type=Path, required=True)
    parser.add_argument("--db", type=Path, default=Path("artifacts/bmw-development/corpus.sqlite3"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    gold, result, grade = (json.loads(p.read_text()) for p in (args.gold, args.result, args.grade))
    score = score_case(gold, result, grade, Corpus(args.db, read_only=True))
    write_ledger(score, args.output)
    print(json.dumps({k: v for k, v in score.items() if k != "judgments"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
