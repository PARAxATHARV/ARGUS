"""Run real Qwen chat turns against a temporary conversation database."""
import argparse
import asyncio
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from argus.chat_agent import ChatOptions, chat_turn
from argus.conversation_store import ConversationStore, parse_attachment
from argus.verifier import claim_status
from argus.web_search import configured_provider

CASES = (
    ("greeting", "Hello", False, "Auto"),
    ("general", "Explain the difference between lithium-ion and solid-state batteries.", False, "General conversation"),
    ("local", "What lithium products did Livent agree to supply BMW?", False, "Auto"),
    ("company", "Which company did BMW invest in for copper extraction?", False, "Auto"),
    ("followup", "Where did they demonstrate their technology?", True, "Auto"),
    ("missing", "How many tonnes did Livent actually ship to BMW in February 2021?", False, "Auto"),
    ("attachment", "What quantities does the attached CSV report?", False, "Auto"),
    ("verification", "What lithium products did Livent agree to supply BMW? Check your claim with verify_claim.",
     False, "Local research"),
    ("current", "What are the latest developments in BMW's battery supply chain?", False, "Auto"),
    ("web_followup", "Can you web search it?", True, "Auto"),
    ("weather", "What's the weather like today in Mannheim?", False, "Auto"),
    ("hybrid", "Compare BMW's historical battery sourcing strategy with current industry developments.", False, "Auto"),
)


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", choices=[case[0] for case in CASES])
    parser.add_argument("--web", action="store_true", help="Permit public queries to configured web provider")
    parser.add_argument("--show-replies", action="store_true")
    args = parser.parse_args()
    provider = configured_provider() if args.web else None
    preceding = {"company": "followup", "current": "web_followup"}

    with TemporaryDirectory(prefix="argus-smoke-") as directory:
        store = ConversationStore(Path(directory) / "chat.sqlite3")
        chat = None
        for key, question, followup, mode in CASES:
            if args.cases and key not in args.cases and preceding.get(key) not in args.cases:
                continue
            if not followup:
                chat = store.create()
            options = ChatOptions(mode=mode, web=args.web)
            attachments = [parse_attachment("probe.csv", b"product,quantity\ncarbonate,12\nhydroxide,18\n")
                           ] if key == "attachment" else []
            row_id = store.add_user(chat, question, options.saved(), attachments)
            row = store.messages(chat)[-1]
            text, result = await chat_turn(store, chat, row, options, provider=provider)
            store.add_reply(chat, row_id, text, result)
            evidence = [source["origin"] for source in result.get("sources", {}).values()]
            operations = [e["tool"] for e in result["events"] if e["event"] == "tool_call"]
            output = {"case": key, "reason": result["reason"], "kind": result["kind"],
                      "seconds": result["seconds"], "tools": operations, "source_origins": evidence,
                      "web_access": result["web_access"], "web_status": result["web_status"],
                      "snapshot": result["snapshot"],
                      "graph_generation": result["graph_generation"],
                      "claim_checks": Counter(claim_status(item) for item in result.get("items", []))}
            if args.show_replies:
                output["reply"] = text
                output["evidence"] = [s["title"] for s in result.get("sources", {}).values()]
                output["activity"] = result["events"]
            print(json.dumps(output, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
