"""ARGUS Streamlit entry point: navigation and shared workspace context."""
import os
from pathlib import Path

import streamlit as st

from argus import research_ui
from argus.conversation_store import DEFAULT_CHAT_DB
from argus.corpus import Corpus
from argus.investigator import DATABASE
from argus.relationships import RelationshipIndex
from argus.ui_components import chat_workspace, conversation_sidebar, load_style, open_store
from argus.web_search import configured_provider
from argus.workspace import document_rows

st.set_page_config(page_title="ARGUS", layout="wide")
st.sidebar.markdown("## :blue[ARGUS]")
st.sidebar.caption("Independent academic research")
navigation = st.sidebar.empty()
load_style()
store = open_store(Path(os.environ.get("ARGUS_CHAT_DB", str(DEFAULT_CHAT_DB))))
provider = configured_provider()
conversation_sidebar(store, provider)
page = navigation.selectbox("Workspace", ["Chat", "Investigate", "Evidence explorer", "Retrieval comparison",
                                          "Relationship graph", "Upload documents", "Evaluation"], key="argus_page")
if page == "Chat":
    chat_workspace(store, provider)
    st.stop()

try:
    corpus = Corpus(DATABASE, read_only=True)
    latest = corpus.research_snapshot(None)
except Exception as exc:
    st.error(f"Cannot open the local research corpus: {exc}")
    st.info("Run the documented BMW development ingestion workflow from the repository root.")
    st.stop()

snapshot = st.sidebar.selectbox("Corpus snapshot", list(range(latest, 0, -1)))
as_of = st.sidebar.date_input("Publication cutoff (optional)", value=None)
graph = RelationshipIndex.open(corpus, snapshot)
rows = document_rows(corpus, snapshot, as_of)
st.sidebar.caption(f"{len(rows)} canonical documents · {sum(r['windows'] for r in rows)} windows")
st.sidebar.caption(f"Graph generation {graph.generation}" if graph else "No matching graph for this snapshot")
st.sidebar.caption("Qwen3.5 4B · 6,144 context · 8 model / 12 tool calls · 90 s")
if graph is None:
    st.sidebar.warning("No older graph is substituted. Build the matching graph on the relationship page.")

# Keep page selection explicit; research decisions belong to the chief agent.
pages = {
    "Investigate": (research_ui.investigation, (corpus, snapshot, as_of, graph)),
    "Evidence explorer": (research_ui.evidence_explorer, (corpus, snapshot, as_of, graph, rows)),
    "Retrieval comparison": (research_ui.retrieval_comparison, (corpus, snapshot, as_of)),
    "Relationship graph": (research_ui.relationship_graph, (corpus, snapshot, as_of, graph)),
    "Upload documents": (research_ui.upload_documents, (store,)),
    "Evaluation": (research_ui.evaluation, ()),
}
render, args = pages[page]
render(*args)
