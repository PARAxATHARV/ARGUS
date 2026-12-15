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

    async def response(*args, **kwargs):
        return "Hello, this is a fixture response.", {"kind": "general", "reason": "completed", "title": "Fixture chat"}
    monkeypatch.setattr(ui, "chat_turn", response)

    app = st_test.AppTest.from_file(str(Path(__file__).resolve().parents[1] / "src/argus/app.py"))
    app = app.run()
    assert not app.exception
    assert any(node.value == "Brave Search configured" for node in app.sidebar.caption)
    assert app.sidebar.selectbox(key="argus_page").value == "Chat"
    app.chat_input[0].set_value("Hello").run()
    assert not app.exception
    chat = app.session_state["argus_active_chat"]
    assert [row["role"] for row in store.messages(chat)] == ["user", "assistant"]
    assert any("fixture response" in node.value for node in app.markdown)
    app.run()
    assert len(store.messages(chat)) == 2
    next(button for button in app.sidebar.button if button.label == "New chat").click().run()
    assert app.session_state["argus_active_chat"] != chat
    next(button for button in app.sidebar.button if button.label == "Fixture chat").click().run()
    assert app.session_state["argus_active_chat"] == chat
    app.sidebar.selectbox(key="argus_page").select("Evaluation").run()
    assert not app.exception
