"""Streamlit chat workspace backed by local conversation services."""
import asyncio
import re
from dataclasses import replace
from importlib.resources import files
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, build_opener

import streamlit as st

from argus.chat_agent import MODES, ChatOptions, chat_turn, research_text
from argus.conversation_store import DEFAULT_CHAT_DB, ConversationStore, parse_attachment
from argus.verifier import claim_status
from argus.web_search import BraveSearch

STARTERS = (
    "What lithium products did Livent agree to supply BMW?",
    "Explain how battery material supply chains work.",
    "Which company did BMW invest in for copper extraction?",
)
TOOL_LABELS = {
    "search_local": "Searching the local corpus",
    "inspect_document": "Inspecting document anchors",
    "read_evidence": "Reopening an evidence passage",
    "search_relationships": "Exploring candidate relationships",
    "inspect_attachment": "Reading a chat attachment",
    "search_web": "Searching public web sources",
    "read_web_source": "Inspecting a public page",
    "verify_claim": "Checking a claim with DeBERTa",
    "compare_evidence": "Comparing source evidence",
    "extract_entities": "Extracting named entities",
    "review_history": "Reviewing prior conversation",
    "remember_context": "Saving conversation context",
    "submit_research": "Reviewing cited findings",
}
STOP_LABELS = {
    "research_submitted": "Research completed", "completed": "Turn completed",
    "deadline": "Time limit reached", "tool_budget": "Tool limit reached",
    "model_budget": "Model-call limit reached", "runtime_error": "Model or service unavailable",
    "interrupted": "Interrupted", "no_research_submission": "Cited answer incomplete",
    "empty_response": "No displayable response",
}
CHECK_LABELS = {
    "entailment": "Textual support", "neutral": "Insufficient evidence",
    "contradiction": "Possible contradiction", "mixed": "Mixed evidence signals",
    "unavailable": "Verifier unavailable", "timed_out": "Check time limit reached",
    "input_too_long": "Evidence exceeds verifier context", "disabled": "Automatic checks off",
    "unassessed": "Unchecked in this reply",
}


@st.cache_resource
def open_store(path=DEFAULT_CHAT_DB):
    return ConversationStore(path)


@st.cache_data(ttl=20, show_spinner=False)
def ollama_available():
    try:
        with build_opener(ProxyHandler({})).open("http://127.0.0.1:11434/api/version", timeout=.8) as response:
            return response.status == 200
    except OSError:
        return False


def safe_markdown(text):
    return text.replace("![", r"\![")


def load_style():
    css = files("argus").joinpath("assets/styles.css").read_text()
    st.html(f"<style>{css}</style>")


def conversation_sidebar(store, provider):
    ss = st.session_state
    if st.sidebar.button("New chat", type="primary", width="stretch", icon=":material/add:"):
        ss["argus_active_chat"] = store.create()
        ss["argus_page"] = "Chat"
    key = ss.get("argus_active_chat")
    active = store.get(key) if key else None
    if key and active is None:
        ss.pop("argus_active_chat", None)
        key = None
    needle = st.sidebar.text_input("Search conversations", placeholder="Search past conversations", key="argus_find")
    with st.sidebar.expander("Recent conversations", expanded=True):
        records = store.list(needle)
        for row in records:
            if st.button(row["title"], key=f"argus_open_{row['id']}", width="stretch",
                         type="primary" if row["id"] == key else "secondary"):
                ss["argus_active_chat"] = row["id"]
                ss["argus_page"] = "Chat"
        if needle and not records:
            st.caption("No matching conversations.")
    with st.sidebar.expander("Archived conversations"):
        for row in store.list(needle, archived=True):
            if st.button(row["title"], key=f"argus_archive_open_{row['id']}", width="stretch"):
                ss["argus_active_chat"] = row["id"]
                ss["argus_page"] = "Chat"
    key = ss.get("argus_active_chat")
    active = store.get(key) if key else None
    if active:
        with st.sidebar.expander("Conversation settings"):
            with st.form("argus_rename_" + key):
                name = st.text_input("Title", active["title"], max_chars=72)
                if st.form_submit_button("Rename") and name.strip():
                    store.rename(key, name)
                    st.rerun()
            archived = active["archived"]
            if st.button("Restore conversation" if archived else "Archive conversation", key="argus_archive_" + key):
                store.archive(key, not archived)
                st.rerun()
            if st.button("Delete conversation", key="argus_delete_" + key):
                ss["argus_delete_pending"] = key
            if ss.get("argus_delete_pending") == key:
                st.warning("Delete this conversation, its citations and its attachments?")
                yes, no = st.columns(2)
                if yes.button("Delete", key="argus_delete_confirm_" + key):
                    store.delete(key)
                    ss.pop("argus_active_chat", None)
                    ss.pop("argus_delete_pending", None)
                    st.rerun()
                if no.button("Cancel", key="argus_delete_cancel_" + key):
                    ss.pop("argus_delete_pending", None)
                    st.rerun()
    st.sidebar.caption("Qwen3.5 4B · " + ("Ollama available" if ollama_available() else "Ollama unreachable"))
    if isinstance(provider, BraveSearch):
        st.sidebar.caption("Brave Search configured")
    else:
        st.sidebar.caption("Web provider configured" if provider else "Web provider unconfigured")


def source_cards(row_id, data):
    sources = data.get("sources") or {}
    if not sources:
        return
    with st.expander(f"Evidence and citations ({len(sources)})"):
        for number, item in sorted(sources.items(), key=lambda pair: int(pair[0])):
            if not item:
                continue
            with st.container(border=True, key=f"argus_source_{row_id}_{number}"):
                st.html(f'<span id="argus-{int(row_id)}-{int(number)}"></span>')
                st.text(f"[{number}]  {item['title']}")
                st.caption(" · ".join(str(x) for x in (item["origin"].title(), item.get("issuer"),
                           item["publication_date"] or "Publication date unknown", item["anchor"]) if x))
                st.text(item["text"])
                st.caption(f"Evidence {item['evidence_id']} · Offsets {item['span_start']}–{item['span_end']}")
                if item.get("retrieved_at"):
                    st.caption(f"Retrieved {item['retrieved_at']}")
                url = item.get("source_url")
                if url and urlsplit(url).scheme in {"http", "https"}:
                    st.link_button("Open source", url, icon=":material/open_in_new:")


def research_body(row, data):
    sources = data.get("sources", {})

    def show(text):
        # Only link numbers assigned by the evidence registry.
        body = re.sub(r"\[(\d+)\]", lambda m: (
            f"[[{m[1]}]](#argus-{row['id']}-{m[1]})" if m[1] in sources else m[0]), text)
        st.markdown(safe_markdown(body))

    if not data.get("items"):
        show(row["text"])
        return
    for item in data["items"]:
        show(research_text([item], []))
        label = CHECK_LABELS[claim_status(item)]
        checks = item.get("checks", {})
        if len(checks) > 1:
            details = [f"[{ref}] {CHECK_LABELS.get(value, value).lower()}" for ref, value in checks.items()]
            label = " · ".join([label, *details])
        st.caption(label)
    if data.get("gaps"):
        show(research_text([], data["gaps"]))


def activity(data):
    events = data.get("events", [])
    with st.expander("Research activity"):
        model_calls = sum(item["event"] == "model_call" for item in events)
        tool_calls = sum(item["event"] == "tool_call" for item in events)
        st.caption(f"{data.get('seconds', 0):.1f} s · {model_calls} model calls · {tool_calls} tool calls · "
                   + STOP_LABELS.get(data.get("reason"), "Turn recorded"))
        if data.get("snapshot") is not None:
            st.caption(f"Corpus snapshot {data['snapshot']} · Graph generation {data.get('graph_generation') or 'unavailable'}")
        cutoff = (data.get("settings") or {}).get("cutoff")
        if cutoff:
            st.caption(f"Publication cutoff {cutoff}")
        if access := data.get("web_access"):
            st.caption(f"Web search · {access}")
        for event in events:
            if event["event"] == "tool_call":
                st.write(TOOL_LABELS.get(event["tool"], event["tool"]))
            elif event["event"] == "web_decision_review":
                st.caption("Qwen checked whether the turn needed web evidence.")
            elif event["event"] == "local_search":
                st.caption(f"{', '.join(event['methods'])} · {event['returned']} passages")
            elif event["event"] == "web_leads_found":
                st.caption(f"{event['returned']} search leads")
            elif event["event"] == "web_source_read":
                st.caption(f"Publisher page read · Evidence [{event['ref']}]")
            elif event["event"] in {"web_finalization_turn", "research_finalization_turn"}:
                st.caption("Finishing with the available evidence and gaps.")
            elif event["event"] == "final_claim_checks":
                st.caption(f"Checking final wording · {event['returned']} new comparisons")
            elif event["event"] == "claim_revision_requested":
                st.caption(f"Review requested for {event['claims']} findings")
            elif event["event"] == "checked_draft_retained":
                st.caption("The turn kept the last complete cited draft.")
            elif event["event"] == "claim_check":
                st.caption(f"Evidence [{event['ref']}] · {event['label']}")
            elif event["event"] in {"capability_error", "web_unavailable", "tool_error", "runtime_error"}:
                detail = event.get("reason") or event.get("tool") or event.get("error_type", "web provider")
                st.caption(f"Capability limitation · {detail}")


def assistant_message(row, chat, *, latest):
    data = row["data"]
    with st.chat_message("assistant"):
        if data["kind"] == "research":
            st.caption("Provisional research · Inspect the cited evidence before relying on findings.")
            research_body(row, data)
            if data.get("web_status"):
                st.caption(data["web_status"])
        elif data["kind"] == "incomplete":
            st.warning(row["text"])
        else:
            if data.get("research_available"):
                st.caption("Local model response · No sources consulted")
            st.markdown(safe_markdown(row["text"]))
        source_cards(row["id"], data)
        activity(data)
        with st.popover("Copy response", icon=":material/content_copy:"):
            st.code(row["text"], language=None, wrap_lines=True)
        if latest and st.button("Regenerate", key=f"argus_regenerate_{row['id']}", icon=":material/refresh:"):
            return row["reply_to"], (data.get("snapshot"), data.get("graph_generation"))
        if latest:
            for index, followup in enumerate(data.get("followups") or []):
                if st.button(followup, key=f"argus_followup_{row['id']}_{index}"):
                    st.session_state["argus_suggested"] = (chat, followup)
                    st.rerun()


def prepare_pending(chat, message, pin=None, *, options=None):
    st.session_state["argus_pending"] = (chat, message, pin, options)
    st.rerun()


def complete_pending(store, chat, row, provider, pin=None, options=None):
    options = options or ChatOptions.from_saved(row["data"])
    if pin and pin[0] is not None:
        options = replace(options, snapshot=pin[0], graph_generation=pin[1])
    with st.chat_message("assistant"):
        status = st.status("Preparing the local model", expanded=False)
        answer = st.empty()

        def progress(kind, value):
            label = TOOL_LABELS.get(value, value) if kind == "tool_call" else f"Qwen · model call {value}"
            status.update(label=label)

        def stream(text):
            answer.markdown(safe_markdown(text))

        try:
            text, data = asyncio.run(chat_turn(store, chat, row, options, provider=provider,
                                              on_activity=progress, on_text=stream))
            store.add_reply(chat, row["id"], text, data)
        except Exception as exc:
            status.update(label="Turn could not be saved", state="error")
            st.error(f"Could not finish the turn ({type(exc).__name__}). Retry the saved message below.")
            return
        status.update(label=STOP_LABELS.get(data["reason"], "Turn finished"),
                      state="error" if data["kind"] == "incomplete" else "complete")
    st.rerun()


def research_controls(provider):
    ss = st.session_state
    with st.container(horizontal=True, vertical_alignment="center"):
        with st.popover("Research controls", icon=":material/tune:"):
            mode = st.selectbox("Mode", MODES, key="argus_mode")
            verify = st.checkbox("Check cited claims", True, key="argus_verify",
                                 disabled=mode == "General conversation",
                                 help="Run the local evidence verifier on the final wording of cited claims.")
            day = st.date_input("Publication cutoff", value=None, key="argus_cutoff")
        # Keep the preference separate from the widget so navigation and
        # Streamlit's widget cleanup cannot reset a deliberate opt-out.
        ss.setdefault("argus_web_preference", provider is not None)
        available = provider is not None and mode not in {"General conversation", "Local research"}
        visible_value = available and ss["argus_web_preference"]
        if ss.get("argus_web_switch") != visible_value:
            ss["argus_web_switch"] = visible_value

        def remember_web_preference():
            ss["argus_web_preference"] = ss["argus_web_switch"]

        enabled = st.toggle("Allow web search", key="argus_web_switch", disabled=not available,
                            on_change=remember_web_preference,
                            help="Qwen can send a search query to the configured provider when a question needs web evidence.")
    if not available:
        st.caption("Web search is off in this mode." if provider is not None else "Web search needs a configured provider.")
    return ChatOptions(mode, available and enabled, verify, day)


def chat_workspace(store, provider):
    ss = st.session_state
    chat = ss.get("argus_active_chat")
    rows = store.messages(chat) if chat else []
    regenerate = None
    if not rows:
        with st.container(key="argus_welcome"):
            st.markdown("# Intelligence, grounded in evidence.")
            st.caption("Investigate supply chains, explore documents and research the web with your local AI assistant.")
            for index, starter in enumerate(STARTERS):
                if st.button(starter, key=f"argus_starter_{index}", icon=":material/arrow_outward:"):
                    ss["argus_suggested"] = (chat, starter)
    else:
        by_hash = {a["hash"]: a["name"] for a in store.attachments(chat)}
        with st.container(key="argus_transcript", height=530, autoscroll=True):
            for index, row in enumerate(rows):
                if row["role"] == "user":
                    with st.chat_message("user"):
                        st.markdown(safe_markdown(row["text"]))
                        for key in row["data"].get("attachments", []):
                            st.caption("Attachment · " + by_hash.get(key, "Local document"))
                else:
                    regenerate = assistant_message(row, chat, latest=index == len(rows) - 1)
    pending = ss.pop("argus_pending", None)
    if pending and pending[0] == chat:
        user_row = next((row for row in rows if row["id"] == pending[1] and row["role"] == "user"), None)
        if user_row:
            complete_pending(store, chat, user_row, provider, *pending[2:])
    if rows and rows[-1]["role"] == "user":
        st.info("This message is saved and has no completed response.")
        if st.button("Retry saved message", key=f"argus_retry_{rows[-1]['id']}"):
            regenerate = (rows[-1]["id"], None)
    options = research_controls(provider)
    if regenerate:
        prepare_pending(chat, *regenerate, options=options)
    value = st.chat_input("Ask ARGUS or attach a document", key="argus_composer",
                          max_chars=3500, max_upload_size=32, accept_file="multiple",
                          file_type=["pdf", "html", "htm", "csv"])
    suggestion = ss.pop("argus_suggested", None)
    text = ""
    if value or (suggestion and suggestion[0] == chat):
        text = value.text if value else suggestion[1]
        uploads = value.files if value else []
        try:
            if len(uploads) > 3 or sum(file.size for file in uploads) > 32 * 1024 * 1024:
                raise ValueError("Attach at most three files totaling 32 MiB for one message.")
            attachments = [parse_attachment(file.name, file.getvalue()) for file in uploads]
            if attachments and not text.strip():
                text = "Summarize the attached documents."
            if not text.strip():
                return
            if chat is None:
                chat = store.create()
                ss["argus_active_chat"] = chat
            message = store.add_user(chat, text.strip(), options.saved(), attachments)
            prepare_pending(chat, message)
        except (ValueError, OSError) as exc:
            st.error(str(exc))


def graph_view(edges):
    """Interactive overview of a bounded set of source-backed candidate assertions."""
    import math
    import altair as alt

    names = sorted({item[key] for item in edges for key in ("subject", "object")})
    coords = {name: (math.cos(i * math.tau / len(names)), math.sin(i * math.tau / len(names)))
              for i, name in enumerate(names)}
    nodes = [{"entity": name, "x": x, "y": y} for name, (x, y) in coords.items()]
    links = [{"x": coords[e["subject"]][0], "y": coords[e["subject"]][1],
              "to_x": coords[e["object"]][0], "to_y": coords[e["object"]][1],
              "subject": e["subject"], "object": e["object"], "predicate": e["predicate"]} for e in edges]
    x = alt.X("x:Q", axis=None, scale=alt.Scale(domain=[-1.2, 1.2]))
    y = alt.Y("y:Q", axis=None, scale=alt.Scale(domain=[-1.2, 1.2]))
    rules = alt.Chart(alt.Data(values=links)).mark_rule(opacity=.45, strokeWidth=2).encode(
        x=x, y=y, x2=alt.X2("to_x:Q"), y2=alt.Y2("to_y:Q"), color="predicate:N",
        tooltip=["subject:N", "predicate:N", "object:N"])
    marks = alt.Chart(alt.Data(values=nodes)).mark_circle(size=85, color="#548bda").encode(
        x=x, y=y, tooltip=["entity:N"])
    st.altair_chart((rules + marks).properties(height=320).interactive(), width="stretch")
