import asyncio
from datetime import date
from unittest.mock import patch

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from argus.agent import Limits
from argus.chat_agent import ChatOptions, chat_turn, memory_inputs
from argus.conversation_store import ConversationStore, parse_attachment
from test_enhanced_search import population


class ScriptedModel(BaseChatModel):
    model: str = "qwen3.5:4b"
    answers: list[AIMessage]

    @property
    def _llm_type(self):
        return "argus-scripted-chat"

    def bind_tools(self, tools, **kwargs):
        return self.bind()

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        answer = self.answers.pop(0)
        return ChatResult(generations=[ChatGeneration(message=answer)])


def call(name, args, index=1):
    return AIMessage(content="", tool_calls=[{"id": f"call-{index}", "name": name, "args": args}])


def run_turn(tmp_path, model, options=None, *, question="What adds graphite?", db=None, attachments=(), **kwargs):
    store = ConversationStore(tmp_path / "chat.sqlite3")
    chat = store.create()
    options = options or ChatOptions()
    store.add_user(chat, question, options.saved(), attachments)
    row = store.messages(chat)[-1]
    result = asyncio.run(chat_turn(store, chat, row, options, db=db or tmp_path / "absent.sqlite3",
                                   model=model, **kwargs))
    return store, chat, row, result


def test_normal_reply_uses_deep_agents_and_no_retrieval(tmp_path):
    model = ScriptedModel(answers=[AIMessage(content="Hello there.\nTITLE: First chat\nFOLLOWUPS: What next?")])
    store, chat, user, (text, data) = run_turn(tmp_path, model, question="Hello")
    assert text == "Hello there."
    assert data["followups"] == ["What next?"]
    assert [event["event"] for event in data["events"]] == ["model_call", "stop"]
    store.add_reply(chat, user["id"], text, data)
    assert ConversationStore(store.path).get(chat)["title"] == "First chat"


def test_research_citations_and_cutoff_are_bound_to_actual_sources(tmp_path):
    corpus, _ = population(tmp_path)
    answers = [call("search_local", {"query": "graphite", "method": "bm25", "rerank": False,
                                    "source_format": "csv", "published_before": "2026-01-01"}),
               call("submit_research", {"items": [{"text": "Graphite production was 8.", "refs": [1]}],
                                        "gaps": []}, 2)]
    store, chat, user, (text, data) = run_turn(tmp_path, ScriptedModel(answers=answers),
                                               ChatOptions(cutoff=date(2024, 12, 31)), db=corpus.path)
    assert text == "Graphite production was 8. [1]"
    source = data["sources"][1]
    assert source["document_id"] == "statistics"
    assert source["publication_date"] == "2024-02-01"
    assert data["policy"] == "provisional-no-release-v1"
    store.add_reply(chat, user["id"], text, data)
    restored = ConversationStore(store.path)
    assert restored.messages(chat)[-1]["data"]["sources"]["1"] == source
    assert restored.register(chat, source) == 1
    assert restored.register(chat, {**source, "evidence_id": "different"}) == 2


def test_citation_without_observation_cannot_finish_research(tmp_path):
    corpus, _ = population(tmp_path)
    answers = [call("search_local", {"query": "graphite", "method": "bm25", "rerank": False}),
               call("submit_research", {"items": [{"text": "Invented", "refs": [999]}], "gaps": []}, 2),
               AIMessage(content="Unverified draft text"), AIMessage(content="More unchecked text")]
    _, _, _, (text, data) = run_turn(tmp_path, ScriptedModel(answers=answers), db=corpus.path)
    assert data["reason"] == "no_research_submission"
    assert "unchecked text" not in text


def test_model_can_verify_compare_and_revise(tmp_path):
    corpus, _ = population(tmp_path)
    class Judge:
        def predict(self, premise, claim):
            return "entailment" if "8" in premise and "8" in claim else "neutral"

    answers = [
        call("search_local", {"query": "graphite", "method": "bm25", "rerank": False, "source_format": "csv"}),
        call("verify_claim", {"claim": "Graphite production was 8.", "refs": [1, 2]}, 2),
        call("compare_evidence", {"first": 1, "second": 2, "proposition": "Graphite production was 8."}, 3),
        call("submit_research", {"items": [{"text": "Graphite production was 8.", "refs": [1, 2]}],
                                 "gaps": []}, 4),
    ]
    with patch("argus.agent_tools.model_resource", return_value=Judge()):
        _, _, _, (_, data) = run_turn(tmp_path, ScriptedModel(answers=answers), db=corpus.path)
    assert data["kind"] == "research"
    assert set(data["items"][0]["checks"].values()) == {"entailment", "neutral"}
    assert sum(e["event"] == "claim_check" for e in data["events"]) == 2
    assert any(e["event"] == "comparison" for e in data["events"])


def test_attachment_is_local_and_multiturn_source_is_reopened(tmp_path):
    attachment = parse_attachment("../report.csv", b"raw,amount\ngraphite,8\n")
    answers = [call("inspect_attachment", {"attachment_id": attachment["hash"]}),
               call("submit_research", {"items": [{"text": "Graphite is listed.", "refs": [1]}],
                                        "gaps": []}, 2)]
    store, chat, row, (text, data) = run_turn(tmp_path, ScriptedModel(answers=answers), attachments=[attachment])
    assert data["sources"][1]["origin"] == "attachment"
    assert attachment["name"] == "report.csv"
    assert not (tmp_path / "absent.sqlite3").exists()
    store.add_reply(chat, row["id"], text, data)
    options = ChatOptions()
    store.add_user(chat, "What number did it report?", options.saved())
    user = store.messages(chat)[-1]
    model = ScriptedModel(answers=[call("read_evidence", {"ref": 1}),
        call("submit_research", {"items": [{"text": "It reports 8.", "refs": [1]}], "gaps": []}, 2)])
    _, reply = asyncio.run(chat_turn(store, chat, user, options, model=model))
    assert reply["sources"][1] == data["sources"][1]


def test_archive_rename_search_deletion_and_atomic_regeneration(tmp_path):
    store = ConversationStore(tmp_path / "chat.sqlite3")
    a, b = store.create(), store.create()
    store.rename(a, "Renamed")
    user = store.add_user(a, "needle 100% in first chat", ChatOptions().saved())
    stale = store.add_reply(a, user, "First response", {"kind": "general"})
    replacement = store.add_reply(a, user, "Edited response", {"kind": "general", "title": "Auto"})
    assert [m["id"] for m in store.messages(a)] == [user, replacement]
    assert replacement == stale or replacement > stale
    assert store.get(a)["title"] == "Renamed"
    assert [r["id"] for r in store.list("100%")] == [a]
    assert store.list("100_") == []
    store.archive(a)
    assert [r["id"] for r in store.list(archived=True)] == [a]
    assert [r["id"] for r in store.list()] == [b]
    store.delete(a)
    assert store.messages(a) == []
    assert store.get(b)


def test_memory_keeps_a_bounded_tail_and_stored_history(tmp_path):
    store = ConversationStore(tmp_path / "chat.sqlite3")
    chat = store.create()
    options = ChatOptions()
    first = store.add_user(chat, "Old entity " * 120, options.saved())
    store.add_reply(chat, first, "A named source [3].", {"kind": "general", "memory": "Old evidence [3]."})
    last = store.add_user(chat, "When was it?", options.saved())
    user = store.messages(chat)[-1]
    prompt, before, older = memory_inputs(store, chat, user, max_chars=80)
    assert prompt[-1]["content"] == "When was it?"
    assert before < last and older
    assert "Old evidence [3]" in prompt[0]["content"]
    assert store.messages(chat, before=before)[0]["id"] == first


def test_disallowed_capability_budget_invalid_tool_and_missing_provider(tmp_path):
    answers = [call("search_web", {"query": "public terms"}), call("search_web", {"query": "more"}, 2)]
    _, _, _, (_, data) = run_turn(tmp_path, ScriptedModel(answers=answers), limits=Limits(4, 1, 5))
    assert data["reason"] == "tool_budget"
    assert len([e for e in data["events"] if e["event"] == "tool_call"]) == 1
    assert not any(e["event"] == "web_request" for e in data["events"])
    answers = [call("search_web", {"query": "public terms"}),
               call("submit_research", {"items": [], "gaps": ["Live web is unavailable."]}, 2)]
    _, _, _, (text, data) = run_turn(tmp_path, ScriptedModel(answers=answers), ChatOptions(web=True))
    assert "unavailable" in text
    assert any(e["event"] == "web_unavailable" for e in data["events"])
    assert not any(e["event"] == "web_request" for e in data["events"])


def test_runtime_failure_and_deadline_have_fallback_copy(tmp_path):
    class StallingModel(ScriptedModel):
        async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
            await asyncio.sleep(10)
    _, _, _, (text, data) = run_turn(tmp_path, StallingModel(answers=[]), limits=Limits(3, 3, .15))
    assert data["reason"] == "deadline" and "limit" in text
    _, _, _, (text, data) = run_turn(tmp_path, ScriptedModel(answers=[]))
    assert data["reason"] == "runtime_error" and "Ollama" in text


def test_invalid_attachments_are_rejected():
    with pytest.raises(ValueError, match="text-bearing"):
        parse_attachment("unsafe.exe", b"data")
    with pytest.raises(ValueError, match="PDF header"):
        parse_attachment("invalid.pdf", b"not a pdf")
