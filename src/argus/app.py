"""Local Streamlit interface for investigator drafts and their source passages."""

import asyncio
import sqlite3

import streamlit as st

from argus.corpus import Corpus
from argus.investigator import DATABASE, MODEL_CACHE, TRACE_DIR, investigate, write_trace

st.set_page_config(page_title="BMW ARGUS", layout="centered")
st.title("BMW ARGUS")

with st.form("investigation"):
    question = st.text_area("Question", max_chars=1200)
    as_of = st.date_input("Source publication cutoff (optional)", value=None)
    checked = st.checkbox("Live checked investigation (provisional)", value=True)
    submitted = st.form_submit_button("Investigate", type="primary")

if submitted:
    st.session_state.pop("investigation", None)
    st.session_state.pop("claim_checks", None)
    try:
        with st.spinner("Searching the local corpus…"):
            result = asyncio.run(investigate(question, as_of=as_of, checked=checked))
            write_trace(result, TRACE_DIR)
            st.session_state["investigation"] = result
    except (OSError, sqlite3.Error, ValueError) as exc:
        st.error(str(exc))

if result := st.session_state.get("investigation"):
    st.subheader("Investigation")
    st.text(result["question"])
    generation = result.get("graph_generation")
    graph_label = f" · Graph generation {generation}" if generation is not None else ""
    st.caption(f"Corpus snapshot {result['snapshot']} · {result['model']}{graph_label}")
    report = result["report"]
    if report and report.get("schema") == "argus-checked-report-v1":
        st.warning("Checked assessment: " + report["status"] + " — no validated BMW publication policy.")
        st.caption("Stop: " + result["reason"] + " · Run: " + result["run_id"])
        for claim in report["provisional_claims"]:
            st.text(claim["claim"])
            st.caption("Withheld · " + claim["status"] + " · " + ", ".join(claim["references"]))
        st.subheader("Gaps and uncertainty")
        for gap in report["gaps"] + report["uncertainty"]:
            st.text(gap)
        for ref, citation in report["cited_evidence"].items():
            with st.expander(ref + " · " + citation["title"]):
                st.text(citation["text"])
                st.caption(str(citation["publication_date"]) + " · " + citation["anchor"])
    elif report:
        st.warning("Unverified draft. Review each claim against its source passage.")
        if report["findings"] and st.button("Check claims locally"):
            from argus.verifier import DebertaNLI, check_claims

            try:
                with st.spinner("Comparing claims with their cited passages…"):
                    judge = DebertaNLI(MODEL_CACHE)
                    st.session_state["claim_checks"] = check_claims(result, Corpus(DATABASE, read_only=True), judge)
            except OSError:
                st.error("The local NLI model could not load. Run `argus prepare-verifier` first.")
            except (ValueError, sqlite3.Error) as exc:
                st.error(str(exc))
        checks = st.session_state.get("claim_checks")
        for index, finding in enumerate(report["findings"]):
            st.text(finding["claim"])
            st.caption("Evidence " + ", ".join(finding["references"]))
            if checks is not None:
                st.caption("Provisional NLI · " + checks[index]["status"].replace("_", " "))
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
