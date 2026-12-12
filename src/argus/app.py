"""Local Streamlit interface for investigator drafts and their source passages."""

import asyncio
import sqlite3

import streamlit as st

from argus.investigator import TRACE_DIR, investigate, write_trace

st.set_page_config(page_title="BMW ARGUS", layout="centered")
st.title("BMW ARGUS")

with st.form("investigation"):
    question = st.text_area("Question", max_chars=1200)
    as_of = st.date_input("Source publication cutoff (optional)", value=None)
    submitted = st.form_submit_button("Investigate", type="primary")

if submitted:
    st.session_state.pop("investigation", None)
    try:
        with st.spinner("Searching the local corpus…"):
            result = asyncio.run(investigate(question, as_of=as_of))
            write_trace(result, TRACE_DIR)
            st.session_state["investigation"] = result
    except (OSError, sqlite3.Error, ValueError) as exc:
        st.error(str(exc))

if result := st.session_state.get("investigation"):
    st.subheader("Investigation")
    st.text(result["question"])
    st.caption(f"Corpus snapshot {result['snapshot']} · {result['model']}")
    if report := result["report"]:
        st.warning("Unverified draft. Check each claim against its source passage.")
        for finding in report["findings"]:
            st.text(finding["claim"])
            st.caption("Evidence " + ", ".join(finding["references"]))
        if report["gaps"]:
            st.subheader("Unresolved questions")
            for gap in report["gaps"]:
                st.text(gap)
        if report["citations"]:
            st.subheader("Source passages")
            for ref, citation in report["citations"].items():
                with st.expander(f"{ref} · {citation['title']}"):
                    st.caption(f"{citation['publication_date']} · {citation['anchor']}")
                    st.text(citation["text"])
                    st.link_button("Open original source", citation["source_url"])
    else:
        st.error(f"The run ended before a draft was accepted ({result['reason']}).")
