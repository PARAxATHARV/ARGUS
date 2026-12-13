"""Matched local model-size comparison, preserving semantic alignment task."""
import argparse
import asyncio
import json
from collections import Counter
from pathlib import Path
from statistics import median
from time import perf_counter

from argus.agent import local_model
from argus.alignment import AXES, Alignment, PROMPT, assess_pairs, selected_pairs
from argus.claim_ledger import digest, read_accepted_trace, write_ledger
from argus.cli import local_ollama
from argus.corpus import Corpus

RELATIONS = {"same", "different", "unknown", "not_applicable"}
TIMING_FIELDS = ("total_duration", "load_duration", "prompt_eval_count", "prompt_eval_duration",
                 "eval_count", "eval_duration")
CONFIG = {"context": 6144, "num_predict": 1800, "temperature": 0, "reasoning": False,
          "timeout_seconds": 90, "selection_mode": "free_quote_v1"}


def load_fixtures(path):
    suite = json.loads(path.read_text())
    if suite.get("schema") != "argus-alignment-development-fixtures-v1":
        raise ValueError("Unexpected fixture schema")
    pairs, labels = [], {}
    for case in suite["cases"]:
        key = "fictional:" + case["id"]
        if key in labels or not case["expected_axes"]:
            raise ValueError("Duplicate fixture ID or empty expectations")
        if set(case["expected_axes"]) - set(AXES) or set(case["expected_axes"].values()) - RELATIONS:
            raise ValueError("Unknown fixture axis or relation")
        labels[key] = case["expected_axes"]
        # Inject a candidate signal to stress-test alignment, not NLI accuracy.
        # Neither the signal nor the expected axis labels enters the model prompt.
        pairs.append({"pair_id": key, "claim": case["claim"], "premise": case["premise"],
                      "passage_only": "contradiction", "contextual": "contradiction",
                      "origin": "fictional_injected_signal"})
    return pairs, labels, digest(suite)


class MeasuredModel:
    def __init__(self, model):
        self.model = model
        self.calls = []

    async def ainvoke(self, messages):
        start = perf_counter()
        measurement = {}
        try:
            response = await self.model.ainvoke(messages)
            metadata = response.response_metadata or {}
            measurement.update({k: metadata[k] for k in TIMING_FIELDS if k in metadata})
            measurement["completed"] = True
            return response
        except Exception as exc:
            measurement.update(completed=False, error_type=type(exc).__name__)
            raise
        finally:
            measurement["wall_seconds"] = perf_counter() - start
            self.calls.append(measurement)


def fixture_score(records, expected):
    total = raw_correct = integrity_correct = 0
    by_axis = {axis: {"total": 0, "raw_correct": 0, "integrity_correct": 0} for axis in AXES}
    for record in records:
        if record["pair_id"] not in expected:
            continue
        alignment = record.get("alignment") or {}
        for axis, relation in expected[record["pair_id"]].items():
            total += 1
            by_axis[axis]["total"] += 1
            correct = alignment.get(axis, {}).get("relation") == relation
            valid = correct and axis not in record.get("invalid_axes", [])
            raw_correct += int(correct)
            integrity_correct += int(valid)
            by_axis[axis]["raw_correct"] += int(correct)
            by_axis[axis]["integrity_correct"] += int(valid)
    return {"scored_axes": total, "raw_correct": raw_correct, "integrity_correct": integrity_correct,
            "raw_relation_accuracy": raw_correct / total if total else None,
            "quote_valid_relation_accuracy": integrity_correct / total if total else None,
            "by_axis": by_axis}


def summarize(records, calls, expected):
    real = [r for r in records if r["origin"] != "fictional_injected_signal"]
    fictional = [r for r in records if r["origin"] == "fictional_injected_signal"]
    def counts(rows):
        return {"pairs": len(rows),
                "schema_and_quote_valid": sum("alignment" in r and not r.get("invalid_axes") for r in rows),
                "invalid_axes": sum(len(r.get("invalid_axes", [])) for r in rows),
                "statuses": dict(Counter(r["status"] for r in rows))}
    timings = sorted(c["wall_seconds"] for c in calls)
    return {
        "real": counts(real), "fictional": counts(fictional),
        "fictional_reference_score": fixture_score(fictional, expected),
        "real_semantic_accuracy": None,
        "real_semantic_review": "pending independent human review",
        "model_calls": len(calls), "failed_model_calls": sum(not c["completed"] for c in calls),
        "median_call_seconds": median(timings) if timings else None,
        "total_call_seconds": sum(timings),
        "p95_call_seconds_nearest_rank": timings[(95 * len(timings) + 99) // 100 - 1] if timings else None,
    }


def residency():
    try:
        # Snapshot of Ollama-reported residency, not measured system-wide peak RAM.
        return [{k: m[k] for k in ("name", "digest", "size", "size_vram", "context_length") if k in m}
                for m in local_ollama("/api/ps")["models"]]
    except (OSError, ValueError, KeyError) as exc:
        return {"unavailable": type(exc).__name__}


async def run(model, pairs, expected, repeats):
    if not 1 <= repeats <= 3 or not 1 <= len(pairs) <= 20:
        raise ValueError("Use 1–3 repeats and 1–20 pairs")
    output = []
    calls = []
    for repeat in range(1, repeats + 1):
        measured = MeasuredModel(model)
        records = await assess_pairs(pairs, measured, max_pairs=len(pairs))
        if len(measured.calls) != len(records):
            raise ValueError("Model-call accounting mismatch")
        for record, timing in zip(records, measured.calls, strict=True):
            output.append({**record, "repeat": repeat, "timing": timing})
        calls.extend(measured.calls)
    return output, summarize(output, calls, expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("artifacts/bmw-development/corpus.sqlite3"))
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--fixtures", type=Path, default=Path("data/alignment-development-fixtures.json"))
    parser.add_argument("--model", choices=("qwen3.5:4b", "qwen3.5:9b"), required=True)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Choose a new benchmark output path")
    draft, sha = read_accepted_trace(args.trace)
    comparison = json.loads(args.comparison.read_text())
    real = selected_pairs(comparison, draft, sha, Corpus(args.db, read_only=True))
    for index, pair in enumerate(real, 1):
        pair["pair_id"] = "real:" + str(index)
    fictional, expected, fixture_key = load_fixtures(args.fixtures)
    pairs = real + fictional
    if not 1 <= len(pairs) <= 20 or not 1 <= args.repeats <= 3:
        raise ValueError("Use 1–20 pairs and 1–3 repeats")
    tags = local_ollama("/api/tags")["models"]
    artifact = next((x for x in tags if x["name"] == args.model), None)
    if artifact is None:
        raise ValueError(f"{args.model} is not installed; prepare it explicitly before benchmarking")
    model = local_model(args.model, CONFIG["timeout_seconds"], num_ctx=CONFIG["context"],
                        num_predict=CONFIG["num_predict"], format=Alignment.model_json_schema())
    before = residency()
    started = perf_counter()
    records, summary = asyncio.run(run(model, pairs, expected, args.repeats))
    after = residency()
    payload = {"schema": "argus-alignment-model-benchmark-v1", "run_id": draft["run_id"],
               "snapshot": draft["snapshot"], "trace_sha256": sha,
               "comparison_sha256": comparison["comparison_sha256"], "fixture_sha256": fixture_key,
               "input_sha256": digest(pairs), "prompt_sha256": digest(PROMPT),
               "model": args.model, "model_digest": artifact["digest"],
               "model_details": artifact.get("details"), "model_file_bytes": artifact.get("size"),
               "config": CONFIG, "repeats": args.repeats, "elapsed_seconds": perf_counter() - started,
               "ollama_residency_before": before, "ollama_residency_after": after,
               "summary": summary, "records": records, "status": "development_benchmark_only",
               "limitations": ["Fictional expected labels are AI-authored development checks, not independent gold.",
                               "Real semantic quality requires blind human review of identical pairs.",
                               "Quote integrity and semantic correctness are separate measurements.",
                               "Injected fictional NLI signals do not measure NLI accuracy.",
                               "Ollama residency snapshots are not peak system unified memory.",
                               "No model is selected automatically and no claim is published."]}
    write_ledger({**payload, "benchmark_sha256": digest(payload)}, args.output)
    print(json.dumps({k: v for k, v in payload.items() if k != "records"} | {
        "output": str(args.output), "pair_results": [
            {"pair_id": r["pair_id"], "repeat": r["repeat"], "status": r["status"],
             "invalid_axes": r.get("invalid_axes", []), "elapsed_seconds": r["timing"]["wall_seconds"]}
            for r in records]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
