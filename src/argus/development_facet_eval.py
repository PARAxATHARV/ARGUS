"""Freeze and compare reviewed DEVELOPMENT cases; not the private final evaluator."""
import argparse
import asyncio
import json
import subprocess
import tomllib
from datetime import date
from pathlib import Path
from time import perf_counter
from statistics import median

from argus.agent import Limits
from argus.claim_ledger import digest, write_ledger
from argus.cli import local_ollama
from argus.corpus import Corpus
from argus.facet_scoring import score_case, rate
from argus.frozen_review import validate
from argus.investigator import investigate, write_trace
from argus.relationships import RelationshipIndex

ARMS = ("baseline", "checked")


def load_bank(path, corpus, snapshot):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    summary = validate(rows, corpus, snapshot, set(), minimum=5)
    if not all(row.get("split") == "development" for row in rows):
        raise ValueError("Only explicitly designated development questions are accepted")
    if len(rows) > 30:
        raise ValueError("Development bank limited to 30 cases")
    for row in rows:
        atoms = [a["atom_id"] for a in row["claims"]]
        if len(set(atoms)) != len(atoms) or any(not a.strip() for a in atoms):
            raise ValueError("Need distinct stable atom IDs")
    return rows, summary


def settings(args):
    with args.config.open("rb") as stream:
        config = tomllib.load(stream)
    artifact = next((x for x in local_ollama("/api/tags")["models"] if x["name"] == config["model"]), None)
    if artifact is None:
        raise ValueError("Required local model absent")
    return {"snapshot": args.snapshot, "graph_generation": args.graph_generation,
            "model": config["model"], "model_digest": artifact["digest"],
            "context_tokens": config["context_tokens"], "limits": config["limits"],
            "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "config_sha256": digest(config), "db_path": str(args.db.resolve())}


def freeze(args):
    corpus = Corpus(args.db, read_only=True)
    corpus.research_snapshot(args.snapshot)
    if RelationshipIndex.open(corpus, args.snapshot, args.graph_generation) is None:
        raise ValueError("Matching graph required")
    rows, summary = load_bank(args.bank, corpus, args.snapshot)
    if not {"exact", "semantic", "multi_hop", "temporal", "abstention"} <= set(r["category"] for r in rows):
        raise ValueError("Include exact, semantic, multi-hop, temporal and absent-evidence cases")
    payload = {"schema": "argus-development-facet-lock-v1", "bank_sha256": digest(rows),
               "settings": settings(args), "summary": summary,
               "primary_metric": "required_facets_correct_and_sufficiently_cited",
               "promotion_rule": "positive paired primary gain; no increase in unsupported claim rate or timeout rate; independent fresh-family confirmation required",
               "scope": "development_only_not_private_test"}
    write_ledger({**payload, "lock_sha256": digest(payload)}, args.lock)
    print(json.dumps(payload, indent=2))


def read_lock(args):
    lock = json.loads(args.lock.read_text())
    if lock.get("lock_sha256") != digest({k: v for k, v in lock.items() if k != "lock_sha256"}):
        raise ValueError("Lock fingerprint mismatch")
    if lock["settings"] != settings(args):
        raise ValueError("Configuration differs from development lock")
    corpus = Corpus(args.db, read_only=True)
    rows, _ = load_bank(args.bank, corpus, args.snapshot)
    if digest(rows) != lock["bank_sha256"]:
        raise ValueError("Development bank changed after freeze")
    return lock, rows, corpus


async def run_arm(args, lock, rows):
    directory = args.directory / args.arm
    if args.arm == "checked":
        prior = json.loads((args.directory / "baseline" / "manifest.json").read_text())
        if prior["lock_sha256"] != lock["lock_sha256"] or prior["case_ids"] != [r["id"] for r in rows]:
            raise ValueError("Complete matching baseline first")
    directory.mkdir(parents=True, exist_ok=False)
    config = lock["settings"]
    records = []
    for index, row in enumerate(rows):
        start = perf_counter()
        try:
            output = await investigate(row["question"], db=args.db, snapshot=args.snapshot,
                                       graph_generation=args.graph_generation,
                                       as_of=date.fromisoformat(row["as_of"]) if row["as_of"] else None,
                                       model_name=config["model"], context_tokens=config["context_tokens"],
                                       limits=Limits(**config["limits"]), retrieval_mode="adaptive",
                                       checked=args.arm == "checked")
        except Exception as exc:
            output = {"question": row["question"], "snapshot": args.snapshot, "as_of": row["as_of"],
                      "reason": "runtime_error", "report": None, "events": [],
                      "error_type": type(exc).__name__}
        output["elapsed_seconds"] = perf_counter() - start
        output["model_digest"] = config["model_digest"]
        if output.get("run_id"):
            output["trace"] = str(write_trace(output, directory / "traces"))
        filename = f"case-{index:03d}.json"
        write_ledger(output, directory / filename)
        records.append({"case_id": row["id"], "file": filename, "output_sha256": digest(output)})
        print(json.dumps({"case_id": row["id"], "arm": args.arm, "reason": output["reason"],
                          "seconds": output["elapsed_seconds"]}), flush=True)
    manifest = {"lock_sha256": lock["lock_sha256"], "case_ids": [r["id"] for r in rows],
                "arm": args.arm, "records": records}
    write_ledger(manifest, directory / "manifest.json")


def grade_packets(args, lock):
    """Expose outputs without arm labels; map by output digest in private grades."""
    packets = []
    for arm in ARMS:
        manifest = json.loads((args.directory / arm / "manifest.json").read_text())
        if manifest["lock_sha256"] != lock["lock_sha256"]:
            raise ValueError("Wrong arm lock")
        for record in manifest["records"]:
            output = json.loads((args.directory / arm / record["file"]).read_text())
            if digest(output) != record["output_sha256"]:
                raise ValueError("Output modified")
            report = output.get("report") or {}
            checked = report.get("schema") == "argus-checked-report-v1"
            findings = report.get("provisional_claims" if checked else "findings", [])
            citations = report.get("cited_evidence" if checked else "citations", {})
            packets.append({"case_id": record["case_id"], "output_sha256": record["output_sha256"],
                            "question": output["question"], "findings": [
                                {"index": i, "claim": f["claim"], "references": f["references"]}
                                for i, f in enumerate(findings)], "citations": citations,
                            "gaps": report.get("gaps", []), "reviewer": "", "review_note": "",
                            "emitted": [{"index": i, "judgment": None, "atom_ids": [],
                                         "semantic_citation_support": None} for i in range(len(findings))]})
    packets.sort(key=lambda p: p["output_sha256"])
    write_ledger(packets, args.output)
    print(json.dumps({"packets": len(packets), "output": str(args.output)}))


def aggregate(rows):
    names = ("required_facets_correct_and_sufficiently_cited", "factual_recall", "factual_precision",
             "incorrect_or_unsupported_rate", "citation_set_coverage")
    return {**{key: rate(sum(r[key]["numerator"] for r in rows), sum(r[key]["denominator"] for r in rows))
               for key in names}, "timeout_rate": rate(sum(r["timeout"] for r in rows), len(rows)),
            "failure_rate": rate(sum(r["failure"] for r in rows), len(rows)),
            "median_seconds": median(r["elapsed_seconds"] for r in rows)}


def score(args, lock, rows, corpus):
    grades = json.loads(args.grades.read_text())
    by_digest = {g["output_sha256"]: g for g in grades}
    if len(by_digest) != len(grades):
        raise ValueError("Duplicate grades")
    scored = {}
    for arm in ARMS:
        manifest = json.loads((args.directory / arm / "manifest.json").read_text())
        if manifest["lock_sha256"] != lock["lock_sha256"] or manifest["case_ids"] != [r["id"] for r in rows]:
            raise ValueError("Mismatched evaluation run")
        if [r["case_id"] for r in manifest["records"]] != manifest["case_ids"]:
            raise ValueError("Missing or reordered cases")
        scores = []
        for gold, rec in zip(rows, manifest["records"], strict=True):
            output = json.loads((args.directory / arm / rec["file"]).read_text())
            if digest(output) != rec["output_sha256"]:
                raise ValueError("Modified result")
            grade = by_digest.pop(rec["output_sha256"])
            if any(type(g["semantic_citation_support"]) is not bool for g in grade["emitted"]):
                raise ValueError("Complete every citation-support judgment")
            row = score_case(gold, output, grade, corpus)
            reason = output["reason"]
            assessment = (output.get("report") or {}).get("assessment_reason")
            row.update(elapsed_seconds=output["elapsed_seconds"], timeout=reason == "deadline" or assessment == "deadline",
                       failure=reason not in ("draft_accepted", "checked_assessment_closed") or
                       assessment in ("verification_unavailable", "runtime_error", "deadline", "model_budget", "tool_budget", "ended_without_report"),
                       model_calls=sum(e["event"] == "model_call" for e in output["events"]),
                       tool_calls=sum(e["event"] == "tool_call" for e in output["events"]))
            scores.append(row)
        scored[arm] = {"aggregate": aggregate(scores), "cases": scores}
    if by_digest:
        raise ValueError("Extra grades")
    a, b = [scored[arm]["aggregate"] for arm in ARMS]
    primary = "required_facets_correct_and_sufficiently_cited"
    def delta(key):
        return None if a[key]["value"] is None or b[key]["value"] is None else b[key]["value"] - a[key]["value"]
    result = {"scope": "development_candidate_quality_not_fact_release",
              "lock_sha256": lock["lock_sha256"], "arms": scored,
              "paired_deltas": {key: delta(key) for key in (primary, "incorrect_or_unsupported_rate", "timeout_rate")},
              "per_case_primary": [{"case_id": x["case_id"], "baseline": x[primary]["value"], "checked": y[primary]["value"]}
                                   for x, y in zip(scored["baseline"]["cases"], scored["checked"]["cases"], strict=True)],
              "promotion": "not_automatic_requires_fresh_family_confirmation_and_review"}
    write_ledger(result, args.output)
    print(json.dumps({**result, "arms": {k: v["aggregate"] for k, v in scored.items()}}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run", "grade-packets", "score"))
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--db", type=Path, default=Path("artifacts/bmw-development/corpus.sqlite3"))
    parser.add_argument("--snapshot", type=int, default=32)
    parser.add_argument("--graph-generation", type=int, default=5)
    parser.add_argument("--config", type=Path, default=Path("configs/phase2.toml"))
    parser.add_argument("--directory", type=Path, default=Path("artifacts/evaluation/development-01"))
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--grades", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze(args)
    else:
        lock, rows, corpus = read_lock(args)
        if args.stage == "run":
            if not args.arm:
                parser.error("--arm required")
            asyncio.run(run_arm(args, lock, rows))
        elif args.stage == "grade-packets":
            if not args.output:
                parser.error("--output required")
            grade_packets(args, lock)
        else:
            if not args.grades or not args.output:
                parser.error("--grades and --output required")
            score(args, lock, rows, corpus)


if __name__ == "__main__":
    main()
