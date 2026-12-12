"""Reproducible commands for the current ARGUS implementation phase."""

import argparse
import asyncio
import json
import platform
import shutil
import subprocess
import sys
import tomllib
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
    args = parser.parse_args()
    if args.command == "doctor":
        return doctor()
    try:
        return asyncio.run(phase_zero(args))
    except (URLError, OSError, ValueError, KeyError) as exc:
        print(f"Phase 0 could not start: {exc}", file=sys.stderr)
        return 2
