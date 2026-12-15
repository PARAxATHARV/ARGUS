from pathlib import Path

import pytest

from argus.conversation_store import ConversationStore

st_test = pytest.importorskip("streamlit.testing.v1")


def test_chat_submission_rerun_history_and_secondary_pages(tmp_path, monkeypatch):
    from argus import ui_components as ui
    store = ConversationStore(tmp_path / "ui.sqlite3")
    monkeypatch.setattr(ui, "open_store", lambda *args: store)
    monkeypatch.setenv("ARGUS_WEB_PROVIDER", "brave")
    monkeypatch.setenv("BRAVE_SEARCH_API_KEY", "fixture-key")
    requested = []

    async def response(store, chat, row, options, **kwargs):
        requested.append(options)
        return "Hello, this is a fixture response.", {"kind": "general", "reason": "completed", "title": "Fixture chat"}
    monkeypatch.setattr(ui, "chat_turn", response)

    app = st_test.AppTest.from_file(str(Path(__file__).resolve().parents[1] / "src/argus/app.py"))
    app = app.run()
    assert not app.exception
    assert any(node.value == "Brave Search configured" for node in app.sidebar.caption)
    assert app.sidebar.selectbox(key="argus_page").value == "Chat"
    assert app.toggle(key="argus_web_switch").value is True
    app.chat_input[0].set_value("Hello").run()
    assert not app.exception
    chat = app.session_state["argus_active_chat"]
    assert [row["role"] for row in store.messages(chat)] == ["user", "assistant"]
    assert requested[-1].mode == "Auto" and requested[-1].web
    assert any("fixture response" in node.value for node in app.markdown)
    app.run()
    assert len(store.messages(chat)) == 2
    next(button for button in app.sidebar.button if button.label == "New chat").click().run()
    assert app.session_state["argus_active_chat"] != chat
    next(button for button in app.sidebar.button if button.label == "Fixture chat").click().run()
    assert app.session_state["argus_active_chat"] == chat
    app.sidebar.selectbox(key="argus_page").select("Evaluation").run()
    assert not app.exception


def test_web_opt_out_mode_and_regenerate_use_current_controls(tmp_path, monkeypatch):
    from argus import ui_components as ui
    store = ConversationStore(tmp_path / "web-ui.sqlite3")
    monkeypatch.setattr(ui, "open_store", lambda *args: store)
    monkeypatch.setenv("ARGUS_WEB_PROVIDER", "brave")
    monkeypatch.setenv("BRAVE_SEARCH_API_KEY", "fixture-key")
    requested = []

    async def response(store, chat, row, options, **kwargs):
        requested.append(options)
        return "Fixture answer", {"kind": "general", "reason": "completed", "snapshot": 41, "graph_generation": 6}
    monkeypatch.setattr(ui, "chat_turn", response)

    app = st_test.AppTest.from_file(str(Path(__file__).resolve().parents[1] / "src/argus/app.py")).run()
    app.toggle(key="argus_web_switch").set_value(False).run()
    app.sidebar.selectbox(key="argus_page").select("Evaluation").run()
    app.sidebar.selectbox(key="argus_page").select("Chat").run()
    assert app.toggle(key="argus_web_switch").value is False
    app.chat_input[0].set_value("Can you web search it?").run()
    assert not app.exception
    assert requested[-1].web is False
    chat = app.session_state["argus_active_chat"]
    assert store.messages(chat)[0]["data"]["web"] is False

    app.toggle(key="argus_web_switch").set_value(True).run()
    next(button for button in app.button if button.label == "Regenerate").click().run()
    assert not app.exception
    assert requested[-1].web is True
    assert (requested[-1].snapshot, requested[-1].graph_generation) == (41, 6)

    app.selectbox(key="argus_mode").select("Local research").run()
    assert app.toggle(key="argus_web_switch").value is False
    assert app.toggle(key="argus_web_switch").disabled
    app.chat_input[0].set_value("Compare local records.").run()
    assert requested[-1].mode == "Local research" and not requested[-1].web
    app.selectbox(key="argus_mode").select("Auto").run()
    assert app.toggle(key="argus_web_switch").value is True


def test_saved_claim_statuses_render_on_their_own_findings():
    app = st_test.AppTest.from_string('''
from argus.ui_components import research_body

research_body({"id": 12}, {"sources": {"1": {}, "2": {}}, "items": [
    {"text": "The site produced 8 tonnes.", "kind": "finding", "refs": [1], "checks": {"1": "entailment"}},
    {"text": "The site shipped 8 tonnes.", "kind": "finding", "refs": [2], "checks": {"2": "neutral"}},
    {"text": "The deal closed in May.", "kind": "finding", "refs": [1], "checks": {"1": "unassessed"}},
]})
''').run()
    assert not app.exception
    assert [label.value for label in app.caption] == ["Textual support", "Insufficient evidence", "Unchecked in this reply"]
    assert "#argus-12-1" in app.markdown[0].value
