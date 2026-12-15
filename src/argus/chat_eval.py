"""Compare agent-selected and automatic citation checks on a reviewed question bank."""
import argparse
import asyncio
import json
import os
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

from argus.agent import DEFAULT_MODEL
from argus.chat_agent import ChatOptions, chat_turn
from argus.cli import local_ollama
from argus.conversation_store import ConversationStore
from argus.corpus import Corpus
from argus.facet_scoring import rate, set_coverage
from argus.frozen_review import load_reviewed
from argus.investigator import DATABASE
from argus.relationships import RelationshipIndex
from argus.verifier import MODEL_ID, MODEL_REVISION, claim_status


def metrics(case, reply):
    findings, citations = cited_output(reply)
    coverage = [set_coverage(atom["evidence_sets"], citations.values()) for atom in case["claims"]]
    abstained = reply["kind"] == "research" and not findings and bool(reply.get("gaps"))
    return {"complete_reference_sets": rate(sum(value == 1 for value in coverage), len(coverage)),
            "gap_only_reply": abstained, "answerability": case["answerability"],
            "findings": len(findings), "nli_flags": sum(claim_status(item) in {"contradiction", "neutral", "mixed"}
                                                        for item in findings), "seconds": reply["seconds"]}


def cited_output(reply):
    if reply["kind"] != "research":
        return [], {}
    return reply.get("items", []), reply.get("sources", {})


async def compare(cases, db, snapshot, generation, emit):
    with TemporaryDirectory(prefix="argus-chat-eval-") as temp:
        store = ConversationStore(Path(temp) / "chat.sqlite3")
        for index, case in enumerate(cases):
            day = date.fromisoformat(case["as_of"]) if case["as_of"] else None
            options = ChatOptions(mode="Local research", cutoff=day, snapshot=snapshot, graph_generation=generation)
            arms = (False, True) if index % 2 == 0 else (True, False)
            for automatic in arms:
                chat = store.create()
                store.add_user(chat, case["question"], options.saved())
                text, reply = await chat_turn(store, chat, store.messages(chat)[-1], options,
                                              db=db, automatic_verification=automatic)
                findings, citations = cited_output(reply)
                # The facet scorer accepts these findings and the exact local citations.
                scoring_input = {"question": case["question"], "snapshot": snapshot, "as_of": case["as_of"],
                                 "reason": reply["reason"], "report": {"citations": citations,
                                 "findings": [{"claim": i["text"], "references": i["refs"]} for i in findings]}}
                emit({"case_id": case["id"], "arm": "automatic" if automatic else "agent_selected",
                      "metrics": metrics(case, reply), "answer": text, "scoring_input": scoring_input,
                      "events": reply["events"]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reviewed", required=True, type=Path)
    parser.add_argument("--db", default=DATABASE, type=Path)
    parser.add_argument("--snapshot", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--development", action="store_true", help="Run a development comparison with no frozen test claim")
    parser.add_argument("--case", action="append", help="Select a case ID in a development comparison")
    args = parser.parse_args()
    if args.case and not args.development:
        parser.error("--case requires --development")
    corpus = Corpus(args.db, read_only=True)
    snapshot = corpus.research_snapshot(args.snapshot)
    cases, review = load_reviewed(args.reviewed, corpus, snapshot, development_only=args.development)
    if args.case:
        cases = [case for case in cases if case["id"] in args.case]
        if {case["id"] for case in cases} != set(args.case):
            parser.error("Unknown development case ID")
    graph = RelationshipIndex.open(corpus, snapshot)
    model = next((entry for entry in local_ollama("/api/tags")["models"] if entry["name"] == DEFAULT_MODEL), None)
    if not model:
        parser.error(f"Install {DEFAULT_MODEL} in Ollama before evaluating")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with os.fdopen(os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as file:
        def emit(row):
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
            file.flush()

        emit({"scope": "development" if args.development else "reviewed_bank", "snapshot": snapshot,
              "graph_generation": graph.generation if graph else None, "model_digest": model["digest"],
              "verifier": f"{MODEL_ID}@{MODEL_REVISION}", "review": review, "cases_selected": len(cases)})
        asyncio.run(compare(cases, args.db, snapshot, graph.generation if graph else 0, emit))
    print(f"Recorded {2 * len(cases)} paired runs in {args.output}")


if __name__ == "__main__":
    main()
