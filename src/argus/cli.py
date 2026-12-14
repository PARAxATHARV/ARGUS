"""Reproducible commands for the current ARGUS implementation phase."""

import argparse
import asyncio
import json
import platform
import shutil
import sqlite3
import subprocess
import sys
import tomllib
from datetime import date
from importlib.metadata import version
from pathlib import Path
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener
from uuid import uuid4

from argus.agent import OLLAMA_URL, SKILL_PATH, Limits, case_passed, investigate, probe_tool_and_json
from argus.fixture import CASES, RECORDS


def local_ollama(path: str) -> dict:
    opener = build_opener(ProxyHandler({}))
    with opener.open(f"{OLLAMA_URL}{path}", timeout=5) as response:
        return json.load(response)


def doctor() -> int:
    memory = None
    if platform.system() == "Darwin":
        result = subprocess.run(
            ["/usr/sbin/sysctl", "-n", "hw.memsize"], capture_output=True, text=True, check=False
        )
        if result.stdout.strip().isdigit():
            memory = int(result.stdout.strip())
    report = {
        "architecture": platform.machine(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "memory_bytes": memory,
        "disk_available_bytes": shutil.disk_usage(".").free,
        "deepagents": version("deepagents"),
        "langchain_ollama": version("langchain-ollama"),
    }
    try:
        report["ollama"] = local_ollama("/api/version")["version"]
        report["models"] = [
            {"tag": model["name"], "digest": model["digest"], "bytes": model["size"]}
            for model in local_ollama("/api/tags")["models"]
        ]
    except (URLError, OSError, ValueError, KeyError) as exc:
        report["ollama_error"] = str(exc)
    print(json.dumps(report, indent=2))
    return int("ollama_error" in report)


async def phase_zero(args: argparse.Namespace) -> int:
    with args.config.open("rb") as stream:
        config = tomllib.load(stream)
    model = args.model or config["model"]
    limits = Limits(**config["limits"])
    model_artifact = next(
        (item for item in local_ollama("/api/tags")["models"] if item["name"] == model), None
    )
    if model_artifact is None:
        print(f"Required local model {model} is missing. Prepare it in Ollama, then rerun.", file=sys.stderr)
        return 2
    case_names = (*CASES, "skills", "tool-budget") if args.case == "all" else (args.case,)
    args.trace_dir.mkdir(parents=True, exist_ok=True)
    trace = args.trace_dir / f"phase0-{uuid4().hex}.jsonl"
    passed = True
    with trace.open("x", encoding="utf-8") as stream:
        for name in case_names:
            case = CASES["direct"] if name in {"skills", "tool-budget"} else CASES[name]
            records = tuple(item for item in RECORDS if item.evidence_id != case.excluded_id)
            question = case.question
            case_limits = limits
            if name == "skills":
                question = f"Read the trusted fixture-evidence skill at {SKILL_PATH} before answering. {question}"
            if name == "tool-budget":
                case_limits = Limits(model_calls=limits.model_calls, tool_calls=0, seconds=limits.seconds)
            result = await investigate(question, records, model, case_limits)
            success = case_passed(case, result)
            if name == "skills":
                success = success and any(item["event"] == "skill_loaded" for item in result["events"])
            if name == "tool-budget":
                success = result["reason"] == "tool_budget" and result["report"] is None
            passed &= success
            stream.write(json.dumps({"case": name, "pass": success, "model": model,
                                     "digest": model_artifact["digest"], **result}) + "\n")
            stream.flush()
            print(f"{'PASS' if success else 'FAIL'} {name}: {result['reason']} ({result['events'][-1]['ms']} ms)", flush=True)
        if args.probe_format:
            try:
                probe = await probe_tool_and_json(model)
            except Exception as exc:
                probe = {"error_type": type(exc).__name__, "detail": str(exc)[:240]}
            print("Tool calling with JSON Schema:", json.dumps(probe))
            stream.write(json.dumps({"probe": "tool_and_json", "model": model, **probe}) + "\n")
    print(f"Fictional fixture trace: {trace}")
    return int(not passed)


def run_corpus(args: argparse.Namespace) -> int:
    from argus.corpus import Corpus
    from argus.embeddings import MiniLM
    from argus.ingestion import manifest_entries
    from argus.ranking import MiniLMReranker, retrieve_strategies

    if args.command == "prepare-embeddings":
        print(MiniLM(args.model_cache, prepare=True).key)
        return 0
    if args.command == "prepare-reranker":
        print(MiniLMReranker(args.model_cache, prepare=True).key)
        return 0
    if args.command == "topic-baseline":
        from argus.topics import topic_baseline

        print(json.dumps(topic_baseline(manifest_entries(args.train), manifest_entries(args.dev)), indent=2))
        return 0
    if args.command != "ingest" and not args.db.is_file():
        raise ValueError(f"Corpus database is missing: {args.db}. Run argus ingest first.")
    corpus = Corpus(args.db, read_only=args.command != "ingest")
    if args.command == "ingest":
        entries = manifest_entries(args.manifest)
        encoder = MiniLM(args.model_cache)
        classifier = None
        if args.topic_train:
            from argus.topics import fit_topic_classifier
            classifier = fit_topic_classifier(manifest_entries(args.topic_train))
        for entry in entries:
            print(json.dumps(corpus.ingest(entry, encoder, topic_classifier=classifier)), flush=True)
        return 0
    if args.command == "evidence":
        passage = corpus.inspect(args.id)
        if args.climate_span and not args.climate_run:
            raise ValueError("--climate-span requires --climate-run")
        if args.climate_run:
            from argus.public_bert import PublicClassifier
            start, end = args.climate_span or (0, len(passage["text"]))
            if not 0 <= start < end <= len(passage["text"]):
                raise ValueError("Climate classification offsets must select a nonempty source excerpt")
            classifier = PublicClassifier(args.climate_run, "climate")
            text = passage["text"][start:end]
            length = len(classifier.tokenizer(text, truncation=False, verbose=False)["input_ids"])
            passage["climate_detection"] = {"classifier": classifier.provenance, "span_start": start,
                                            "span_end": end, "truncated": length > 512,
                                            "label": classifier.predict(text)}
        print(json.dumps(passage, indent=2))
        return 0
    strategies = (args.strategy,) if args.command == "retrieve" else args.strategies
    encoder = MiniLM(args.model_cache) if set(strategies) & {"dense", "rrf", "rerank"} else None
    try:
        reranker = MiniLMReranker(args.model_cache) if "rerank" in strategies else None
    except OSError as exc:
        raise ValueError("The local relevance model could not load. Run argus prepare-reranker first.") from exc
    for result in retrieve_strategies(
        corpus, args.question, strategies, encoder=encoder, reranker=reranker,
        snapshot=args.snapshot, as_of=args.as_of, top_k=args.top_k, candidate_k=args.candidate_k,
    ):
        print(json.dumps(result, ensure_ascii=False))
    return 0


def parse_strategies(value: str) -> tuple[str, ...]:
    from argus.ranking import STRATEGIES

    names = tuple(name.strip() for name in value.split(","))
    if set(names) - set(STRATEGIES) or len(names) != len(set(names)):
        raise argparse.ArgumentTypeError("Choose distinct strategies from bm25,dense,rrf,rerank.")
    return names


def corpus_commands(commands):
    from argus.ranking import DEFAULT_CANDIDATE_K, STRATEGIES

    database = Path("artifacts/phase1/corpus.sqlite3")
    cache = Path("artifacts/models")
    prepare = commands.add_parser("prepare-embeddings", help="Download the pinned MiniLM model once")
    prepare.add_argument("--model-cache", type=Path, default=cache)
    reranker = commands.add_parser("prepare-reranker", help="Download the pinned passage relevance model")
    reranker.add_argument("--model-cache", type=Path, default=cache)

    ingest = commands.add_parser("ingest", help="Index a local JSONL document manifest")
    ingest.add_argument("--manifest", type=Path, required=True)
    ingest.add_argument("--db", type=Path, default=database)
    ingest.add_argument("--model-cache", type=Path, default=cache)
    ingest.add_argument("--topic-train", type=Path, help="Local labeled training manifest for learned topic predictions")

    evidence = commands.add_parser("evidence", help="Resolve a stable source evidence ID")
    evidence.add_argument("--id", required=True)
    evidence.add_argument("--db", type=Path, default=database)
    evidence.add_argument("--climate-run", type=Path, help="Classify a source excerpt for climate-related content")
    evidence.add_argument("--climate-span", nargs=2, type=int, metavar=("START", "END"),
                          help="Select paragraph offsets within the stored span (default: entire span)")

    retrieve = commands.add_parser("retrieve", help="Return cited passages from one retrieval strategy")
    retrieve.add_argument("--strategy", choices=STRATEGIES, required=True)
    compare = commands.add_parser("compare", help="Compare ranked evidence on the same snapshot")
    compare.add_argument("--strategies", type=parse_strategies, default=("bm25", "dense"))
    for command in (retrieve, compare):
        command.add_argument("--question", required=True)
        command.add_argument("--snapshot", type=int)
        command.add_argument("--as-of", type=date.fromisoformat)
        command.add_argument("--top-k", type=int, default=5)
        command.add_argument("--candidate-k", type=int, default=DEFAULT_CANDIDATE_K,
                             help="Per-retriever window depth for fusion and reranking")
        command.add_argument("--db", type=Path, default=database)
        command.add_argument("--model-cache", type=Path, default=cache)

    classify = commands.add_parser("topic-baseline", help="Evaluate a TF-IDF/logistic-regression topic model")
    classify.add_argument("--train", type=Path, required=True)
    classify.add_argument("--dev", type=Path, required=True)

    evaluate = commands.add_parser("retrieval-checks", help="Run the development passage coverage checks")
    evaluate.add_argument("--cases", type=Path, default=Path("data/development-retrieval-checks.jsonl"))
    evaluate.add_argument("--db", type=Path, default=Path("artifacts/bmw-development/corpus.sqlite3"))
    evaluate.add_argument("--model-cache", type=Path, default=cache)
    evaluate.add_argument("--snapshot", type=int)
    evaluate.add_argument("--top-k", type=int, default=5)
    evaluate.add_argument("--candidate-k", type=int, default=DEFAULT_CANDIDATE_K)


def run_retrieval_checks(args: argparse.Namespace) -> int:
    from argus.corpus import Corpus
    from argus.embeddings import MiniLM
    from argus.ranking import MiniLMReranker
    from argus.retrieval_eval import evaluate_retrieval, load_checks

    cases = load_checks(args.cases)
    corpus = Corpus(args.db, read_only=True)
    payload = evaluate_retrieval(
        corpus, cases, encoder=MiniLM(args.model_cache), reranker=MiniLMReranker(args.model_cache),
        snapshot=args.snapshot, top_k=args.top_k, candidate_k=args.candidate_k,
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def run_investigation(args: argparse.Namespace) -> int:
    from argus.investigator import CONTEXT_TOKENS, investigate, write_trace

    with args.config.open("rb") as stream:
        config = tomllib.load(stream)
    model = args.model or config["model"]
    artifact = next((item for item in local_ollama("/api/tags")["models"] if item["name"] == model), None)
    if artifact is None:
        raise ValueError(f"Required local model {model} is missing from Ollama.")
    result = asyncio.run(investigate(
        args.question, db=args.db, snapshot=args.snapshot, as_of=args.as_of, model_name=model,
        model_cache=args.model_cache, limits=Limits(**config["limits"]),
        strategy=args.strategy, subquestions=tuple(args.subquestion),
        context_tokens=config.get("context_tokens", CONTEXT_TOKENS),
        graph_generation=args.graph_generation, use_graph=not args.no_graph,
        enable_reranker=args.rerank, enable_checkpoints=args.checkpoints,
        enable_enhanced_search=args.enhanced_search, retrieval_mode=args.retrieval_mode,
        decode_submission_arrays=args.decode_submission_arrays,
        enable_source_followup=args.source_followup, checked=args.checked,
    ))
    result["model_digest"] = artifact["digest"]
    trace = write_trace(result, args.trace_dir)
    print(json.dumps({**result, "trace": str(trace)}, ensure_ascii=False, indent=2))
    return int(result["report"] is None)


def run_verifier(args: argparse.Namespace) -> int:
    from argus.corpus import Corpus
    from argus.verifier import MODEL_ID, MODEL_REVISION, DebertaNLI, check_claims, read_trace

    prepare = args.command == "prepare-verifier"
    if not prepare:
        draft = read_trace(args.trace)
        corpus = Corpus(args.db, read_only=True)
    if not prepare and args.bert_run:
        from argus.public_bert import PublicClassifier
        judge = PublicClassifier(args.bert_run, "anli")
        checkpoint = judge.provenance
    else:
        try:
            judge = DebertaNLI(args.model_cache, prepare=prepare)
        except OSError as exc:
            if not prepare:
                raise ValueError("The local NLI model could not load. Run argus prepare-verifier first.") from exc
            raise
        checkpoint = {"model": MODEL_ID, "revision": MODEL_REVISION}
    if prepare:
        print(json.dumps(checkpoint))
        return 0
    if args.ledger_output is not None:
        from argus.claim_ledger import build_ledger, read_accepted_trace, write_ledger

        draft, trace_sha = read_accepted_trace(args.trace)
        ledger = build_ledger(draft, corpus, judge, trace_sha256=trace_sha, verifier=checkpoint)
        write_ledger(ledger, args.ledger_output)
        print(json.dumps({"ledger": str(args.ledger_output), "ledger_sha256": ledger["ledger_sha256"],
                          "run_id": ledger["run_id"], "snapshot": ledger["snapshot"],
                          "status": ledger["status"], "claims": ledger["claims"]}, ensure_ascii=False, indent=2))
        return 0
    results = check_claims(draft, corpus, judge)
    print(json.dumps({
        "run_id": draft["run_id"], "snapshot": draft["snapshot"], "status": "unverified_draft",
        "check": checkpoint, "findings": results,
    }, ensure_ascii=False, indent=2))
    return 0


def run_relationships(args: argparse.Namespace) -> int:
    from argus.corpus import Corpus
    from argus.ner import MODEL_ID, MODEL_REVISION, DistilBertNER
    from argus.relation_extraction import extract_graph, load_aliases
    from argus.relationships import RelationshipIndex

    if args.command == "prepare-ner":
        DistilBertNER(args.model_cache, prepare=True)
        print(json.dumps({"model": MODEL_ID, "revision": MODEL_REVISION}))
        return 0
    reader = Corpus(args.db, read_only=True)
    snapshot = reader.research_snapshot(args.snapshot)
    if args.command in {"graph-search", "graph-mentions"}:
        graph = RelationshipIndex.open(reader, snapshot, args.generation)
        if graph is None:
            raise ValueError(f"No relationship index for snapshot {snapshot}. Run argus graph-build first.")
        if args.command == "graph-mentions":
            output = {"document_id": args.document, "snapshot": snapshot, "generation": graph.generation,
                      "mentions": graph.mentions(args.document, args.as_of)}
        else:
            output = graph.search(args.seed, target=args.target, depth=args.depth, limit=args.limit, as_of=args.as_of)
    else:
        artifact = next((item for item in local_ollama("/api/tags")["models"] if item["name"] == args.model), None)
        if artifact is None:
            raise ValueError(f"Required local model {args.model} is missing from Ollama.")
        if args.all_windows:
            from argus.full_graph import build_full_graph
            output = asyncio.run(build_full_graph(
                Corpus(args.db), snapshot, load_aliases(args.aliases),
                args.model_cache, args.model, artifact["digest"],
                max_new_windows=args.max_new_windows,
            ))
        else:
            if args.max_new_windows is not None:
                raise ValueError("--max-new-windows requires --all-windows")
            output = asyncio.run(extract_graph(
                Corpus(args.db), snapshot, args.document, args.windows_per_document,
                load_aliases(args.aliases), args.model_cache, args.model, artifact["digest"],
            ))
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0


def relationship_commands(commands):
    prepare = commands.add_parser("prepare-ner", help="Download the pinned local NER checkpoint")
    build = commands.add_parser("graph-build", help="Index candidate relationships and NER mentions")
    search = commands.add_parser("graph-search", help="Retrieve source-backed paths from a pinned graph")
    mentions = commands.add_parser("graph-mentions", help="Inspect stored NER mentions for a source document")
    for command in (build, search, mentions):
        command.add_argument("--db", type=Path, default=Path("artifacts/bmw-development/corpus.sqlite3"))
        command.add_argument("--snapshot", type=int)
    for command in (prepare, build):
        command.add_argument("--model-cache", type=Path, default=Path("artifacts/models"))
    build.add_argument("--model", choices=("qwen3.5:2b", "qwen3.5:4b", "qwen3.5:9b"), default="qwen3.5:4b")
    build.add_argument("--aliases", type=Path, default=Path("data/development-entity-aliases.json"))
    coverage = build.add_mutually_exclusive_group(required=True)
    coverage.add_argument("--document", action="append", help="Specify each selected corpus document ID")
    coverage.add_argument("--all-windows", action="store_true", help="Process every active canonical evidence window")
    build.add_argument("--max-new-windows", type=int, help="Bound uncached windows processed per full-graph invocation")
    build.add_argument("--windows-per-document", type=int, default=2)
    search.add_argument("--seed", required=True, help="An exact entity or reviewed alias")
    search.add_argument("--target", help="Optional exact target entity or alias")
    search.add_argument("--depth", type=int, default=2)
    search.add_argument("--limit", type=int, default=5)
    mentions.add_argument("--document", required=True, help="Corpus document ID")
    for command in (search, mentions):
        command.add_argument("--as-of", type=date.fromisoformat)
        command.add_argument("--generation", type=int, help="Select a previous relationship index at the chosen snapshot")


def main() -> int:
    parser = argparse.ArgumentParser(prog="argus")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor", help="Check the Python environment and local Ollama service")
    phase = commands.add_parser("phase0", help="Run the real local agent on fictional fixtures")
    phase.add_argument("--config", type=Path, default=Path("configs/phase0.toml"))
    phase.add_argument("--model", choices=("qwen3.5:2b", "qwen3.5:4b", "qwen3.5:9b"))
    phase.add_argument("--case", default="all", choices=("all", *CASES, "skills", "tool-budget"))
    phase.add_argument("--trace-dir", type=Path, default=Path("artifacts/phase0"))
    phase.add_argument("--probe-format", action="store_true")
    corpus_commands(commands)
    relationship_commands(commands)
    query = commands.add_parser("query", help="Run a bounded local investigation and return an unverified draft")
    query.add_argument("--question", required=True)
    query.add_argument("--db", type=Path, default=Path("artifacts/bmw-development/corpus.sqlite3"))
    query.add_argument("--snapshot", type=int)
    query.add_argument("--as-of", type=date.fromisoformat)
    query.add_argument("--model", choices=("qwen3.5:2b", "qwen3.5:4b", "qwen3.5:9b"))
    query.add_argument("--model-cache", type=Path, default=Path("artifacts/models"))
    query.add_argument("--config", type=Path, default=Path("configs/phase2.toml"))
    query.add_argument("--trace-dir", type=Path, default=Path("artifacts/investigations"))
    query.add_argument("--strategy", choices=("agent", "single-pass", "fixed"), default="agent")
    query.add_argument("--subquestion", action="append", default=[], help="Predefine a fixed retrieval query")
    query.add_argument("--rerank", action="store_true", help="Expose local relevance ranking over retrieved references")
    query.add_argument("--checkpoints", action="store_true", help="Experimental unverified candidate diagnostics")
    query.add_argument("--enhanced-search", action="store_true", help="Legacy enhanced retrieval ablation")
    query.add_argument("--retrieval-mode", choices=("adaptive", "unified", "legacy"), help="Default: agent-selected adaptive retrieval; unified is always-all baseline")
    query.add_argument("--checked", action="store_true", help="Live provisional verification and one bounded repair; no automatic BMW fact release")
    query.add_argument("--source-followup", action="store_true", help="Experimental agent-controlled search within a previously retrieved document")
    query.add_argument("--decode-submission-arrays", action="store_true", help="Experimental lossless JSON array transport decoding before the strict draft gate")
    graph_options = query.add_mutually_exclusive_group()
    graph_options.add_argument("--graph-generation", type=int, help="Pin a relationship index for the corpus snapshot")
    graph_options.add_argument("--no-graph", action="store_true", help="Run the investigator with lexical and dense tools")
    prepare_verifier = commands.add_parser("prepare-verifier", help="Download the pinned local NLI checkpoint")
    check_draft = commands.add_parser("check-draft", help="Run provisional NLI on claims in an existing trace")
    for command in (prepare_verifier, check_draft):
        command.add_argument("--model-cache", type=Path, default=Path("artifacts/models"))
    check_draft.add_argument("--trace", type=Path, required=True)
    check_draft.add_argument("--bert-run", type=Path, help="Assess the draft with a fitted public NLI checkpoint")
    check_draft.add_argument("--ledger-output", type=Path, help="Write a new provisional claim-assessment ledger")
    check_draft.add_argument("--db", type=Path, default=Path("artifacts/bmw-development/corpus.sqlite3"))
    args = parser.parse_args()
    if args.command == "doctor":
        return doctor()
    try:
        if args.command == "phase0":
            return asyncio.run(phase_zero(args))
        if args.command == "query":
            return run_investigation(args)
        if args.command == "retrieval-checks":
            return run_retrieval_checks(args)
        if args.command in {"prepare-verifier", "check-draft"}:
            return run_verifier(args)
        if args.command in {"prepare-ner", "graph-build", "graph-search", "graph-mentions"}:
            return run_relationships(args)
        return run_corpus(args)
    except (URLError, OSError, ValueError, KeyError, sqlite3.Error) as exc:
        print(f"ARGUS {args.command}: {exc}", file=sys.stderr)
        return 2
