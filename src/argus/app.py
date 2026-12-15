"""BMW ARGUS local research workspace."""
import asyncio
import json
import os
from datetime import date
from pathlib import Path
from time import perf_counter

import streamlit as st

from argus.conversation_store import DEFAULT_CHAT_DB
from argus.corpus import Corpus
from argus.investigator import DATABASE, MODEL_CACHE, TRACE_DIR, investigate, write_trace
from argus.relationships import RelationshipIndex, graph_build
from argus.workspace import climate_document, document_rows, document_spans, store_upload
from argus.agent_tools import model_resource, with_models

from argus.ui_components import chat_workspace, conversation_sidebar, graph_view, load_style, open_store
from argus.web_search import configured_provider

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


def show_source(citation, label):
    with st.expander(label + " · " + citation.get("title", citation.get("document_id", "Source"))):
        st.caption(f"{citation.get('publication_date', '')} · {citation['anchor']}")
        st.text(citation["text"])
        st.caption(f"Evidence ID: {citation['evidence_id']}")
        if "span_start" in citation:
            st.caption(f"Canonical character offsets: {citation['span_start']}–{citation['span_end']}")
        if citation.get("source_url"):
            st.markdown("[Open original source](" + citation["source_url"] + ")")


def climate_model(path):
    from argus.public_bert import PublicClassifier
    return PublicClassifier(path, "climate")


def download(label, value, filename):
    st.download_button(label, json.dumps(value, indent=2, ensure_ascii=False),
                       file_name=filename, mime="application/json")


if page == "Investigate":
    st.header("Evidence-grounded investigation")
    st.caption("Adaptive BM25, dense retrieval and matching graph; claims are provisional, not verified BMW facts.")
    with st.form("form_investigation"):
        question = st.text_area("Question", max_chars=1200,
                                placeholder="What lithium products did Livent agree to supply BMW?")
        checked = st.checkbox("Live checked investigation", value=True)
        submitted = st.form_submit_button("Investigate", type="primary")
    if submitted:
        st.session_state.pop("result_investigation", None)
        st.session_state.pop("claim_checks", None)
        try:
            with st.spinner("Running the bounded local investigator…"):
                started = perf_counter()
                result = asyncio.run(investigate(question, snapshot=snapshot, as_of=as_of, checked=checked,
                                                 graph_generation=graph.generation if graph else None,
                                                 use_graph=graph is not None, retrieval_mode="adaptive"))
                result["elapsed_seconds"] = perf_counter() - started
                write_trace(result, TRACE_DIR)
                st.session_state["result_investigation"] = result
        except Exception as exc:
            st.error(f"Investigation failed ({type(exc).__name__}): {exc}")
    if result := st.session_state.get("result_investigation"):
        st.subheader(result["question"])
        st.caption(f"Snapshot {result['snapshot']} · Graph {result.get('graph_generation')} · "
                   f"Cutoff {result.get('as_of') or 'none'} · {result['model']}")
        cols = st.columns(3)
        cols[0].metric("Elapsed", f"{result['elapsed_seconds']:.1f} s")
        cols[1].metric("Model calls", sum(e["event"] == "model_call" for e in result["events"]))
        cols[2].metric("Tool calls", sum(e["event"] == "tool_call" for e in result["events"]))
        st.caption("Stop: " + result["reason"] + " · Run: " + result["run_id"])
        report = result["report"]
        if report and report.get("schema") == "argus-checked-report-v1":
            st.warning("Checked assessment: " + report["status"] + " — no validated publication policy.")
            st.subheader("Provisional claims (withheld)")
            for claim in report["provisional_claims"]:
                st.text(claim["claim"])
                st.caption(claim["status"] + " · " + ", ".join(claim["references"]))
            st.subheader("Gaps and uncertainty")
            for gap in report["gaps"] + report["uncertainty"]:
                st.text(gap)
            st.subheader("Cited source passages")
            for ref, citation in report["cited_evidence"].items():
                show_source(citation, ref)
        elif report:
            st.warning("Unverified draft. Inspect its evidence before relying on any claim.")
            if report["findings"] and st.button("Check claims locally"):
                from argus.verifier import DebertaNLI, check_claims
                try:
                    with st.spinner("Comparing claims with cited text…"):
                        st.session_state["claim_checks"] = check_claims(result, corpus, DebertaNLI(MODEL_CACHE))
                except Exception as exc:
                    st.error(f"Local verifier unavailable: {exc}")
            for i, finding in enumerate(report["findings"]):
                st.text(finding["claim"])
                st.caption("Evidence " + ", ".join(finding["references"]))
                if checks := st.session_state.get("claim_checks"):
                    st.caption("Provisional NLI · " + checks[i]["status"].replace("_", " "))
            if report["gaps"]:
                st.subheader("Unresolved questions")
                for gap in report["gaps"]:
                    st.text(gap)
            st.subheader("Cited source passages")
            for ref, citation in report["citations"].items():
                show_source(citation, ref)
        else:
            st.error("No accepted draft: " + result["reason"])
        with st.expander("Full agent trace and verification details"):
            st.json(result)
        download("Download investigation JSON", result, result["run_id"] + ".json")

elif page == "Evidence explorer":
    st.header("Evidence explorer")
    if not rows:
        st.info("No eligible canonical documents at this cutoff.")
    else:
        st.dataframe([{k: r[k] for k in ("document_id", "title", "publication_date", "format", "spans", "windows")}
                      for r in rows], hide_index=True)
        doc = st.selectbox("Source document", [r["document_id"] for r in rows])
        selected = next(r for r in rows if r["document_id"] == doc)
        with st.expander("Source metadata"):
            st.json(selected)
        spans = document_spans(corpus, snapshot, doc, as_of)
        if spans:
            selected_id = st.selectbox("Canonical passage", [s["evidence_id"] for s in spans],
                                       format_func=lambda key: next(s["anchor"] for s in spans if s["evidence_id"] == key))
            passage = corpus.inspect(selected_id, snapshot=snapshot, as_of=as_of)
            st.caption(passage["anchor"] + " · " + selected_id)
            st.text(passage["text"])
            if graph:
                with st.expander("Extracted entity mentions for this document"):
                    st.dataframe(graph.mentions(doc, as_of), hide_index=True)
            run = next((candidate for name in ("final-01", "bert-01")
                        if ((candidate := Path("artifacts/labeled/climate") / name) / "fit.json").is_file()), None)
            if run and st.button("Assess the indexed document with climate BERT"):
                try:
                    with st.spinner("Assessing canonical source units…"):
                        report = with_models(lambda: climate_document(corpus, snapshot, as_of, spans,
                                             model_resource(climate_model, run)))
                    st.write(report["label"])
                    st.caption(f"{report['assessed']} assessed · {report['unassessed']} unassessed · "
                               f"{report['overlength']} exceeded the token limit")
                    st.dataframe(report["units"], hide_index=True)
                    st.caption("Paragraph model applied to indexed source units. Document-level accuracy is unmeasured.")
                except Exception as exc:
                    st.error(str(exc))

elif page == "Retrieval comparison":
    st.header("Compare retrieval strategies")
    st.caption("Same question, snapshot and cutoff. Ranking scores are method-specific, not directly comparable.")
    with st.form("compare"):
        q = st.text_area("Search query", max_chars=1200)
        methods = st.multiselect("Strategies", ["bm25", "dense", "rrf", "rerank"],
                                 default=["bm25", "dense", "rerank"])
        k = st.slider("Returned passages", 1, 10, 5)
        compare = st.form_submit_button("Compare", type="primary")
    if compare:
        st.session_state.pop("comparison", None)
        try:
            from argus.embeddings import MiniLM
            from argus.ranking import MiniLMReranker, retrieve_strategies
            with st.spinner("Retrieving and ranking passages…"):
                def compare_methods():
                    encoder = model_resource(MiniLM, MODEL_CACHE) if set(methods) - {"bm25"} else None
                    reranker = model_resource(MiniLMReranker, MODEL_CACHE) if "rerank" in methods else None
                    result = []
                    for method in methods:
                        started = perf_counter()
                        ranked, = retrieve_strategies(corpus, q, (method,), encoder=encoder, reranker=reranker,
                                                      top_k=k, snapshot=snapshot, as_of=as_of)
                        result.append({**ranked, "elapsed_ms": (perf_counter() - started) * 1000, "top_k": k})
                    return result

                results = with_models(compare_methods)
                st.session_state["comparison"] = {"query": q, "snapshot": snapshot,
                                                  "as_of": str(as_of), "results": results}
        except Exception as exc:
            st.error(f"Comparison failed: {exc}")
    if comparison := st.session_state.get("comparison"):
        st.caption(f"{comparison['query']} · Snapshot {comparison['snapshot']} · Cutoff {comparison['as_of']}")
        for result in comparison["results"]:
            st.subheader(result["strategy"].upper())
            if "elapsed_ms" in result:
                st.caption(f"{result['elapsed_ms']:.1f} ms · {result['top_k']} requested passages · model loading excluded")
            for hit in result["hits"]:
                show_source(hit, f"Rank {hit['rank']} · Score {hit.get('score')}")
        download("Download comparison", comparison, "retrieval-comparison.json")

elif page == "Relationship graph":
    st.header("Relationship graph")
    st.caption("Extracted candidate assertions, not proof of material flow or legal ownership.")
    if graph is None:
        st.info("No completed graph for the selected snapshot. Build it using the same cached extraction configuration.")
        if st.button("Build matching graph", type="primary"):
            try:
                from argus.cli import local_ollama
                from argus.full_graph import build_full_graph
                previous = graph_build(corpus)
                if previous is None:
                    raise ValueError("No previous graph configuration; use the documented graph-build CLI.")
                meta = json.loads(previous["metadata"])
                model = next(m for m in local_ollama("/api/tags")["models"] if m["name"] == meta["model"])
                if model["digest"] != meta["model_digest"]:
                    raise ValueError("Local model digest differs from the previous extraction configuration")
                with st.spinner("Indexing missing windows; cached windows are reused…"):
                    result = asyncio.run(build_full_graph(Corpus(DATABASE), snapshot, meta["aliases"],
                                                         MODEL_CACHE, meta["model"], model["digest"]))
                st.success(f"Graph {result['status']} — generation {result['generation']}. Reload this page.")
                st.json(result)
            except Exception as exc:
                st.error(f"Graph build failed: {exc}")
    else:
        edges = graph.edges(as_of)
        st.metric("Candidate assertions", len(edges))
        if edges:
            predicates = st.multiselect("Relationship types", sorted({e["predicate"] for e in edges}))
            entities = sorted({e[key] for e in edges for key in ("subject", "object")})
            entity = st.selectbox("Filter by entity", [None, *entities], format_func=lambda value: value or "All entities")
            filtered = [e for e in edges if (not predicates or e["predicate"] in predicates)
                        and (not entity or entity in (e["subject"], e["object"]))]
            if filtered:
                graph_view(filtered[:28])
                if len(filtered) > 28:
                    st.caption(f"Showing 28 of {len(filtered)} matching assertions. Filter for a narrower view.")
                chosen = st.selectbox("Inspect an edge", list(range(len(filtered))),
                                      format_func=lambda i: " → ".join(filtered[i][k] for k in
                                                                        ("subject", "predicate", "object")))
                show_source(filtered[chosen]["source"], "Selected assertion")
        with st.form("paths"):
            seed = st.text_input("Starting entity")
            target = st.text_input("Target entity (optional)")
            depth = st.slider("Maximum hops", 1, 3, 2)
            search = st.form_submit_button("Find paths")
        if search:
            try:
                result = graph.search(seed, target=target or None, depth=depth, as_of=as_of)
                st.caption(result["status"])
                for path in result["paths"]:
                    st.write(" → ".join(path["entities"]))
                    for step in path["steps"]:
                        edge = step["assertion"]
                        show_source(edge["source"], f"{edge['subject']} · {edge['predicate']} · {edge['object']}")
                download("Download paths", result, "graph-paths.json")
            except Exception as exc:
                st.error(str(exc))

elif page == "Upload documents":
    st.header("Incremental document upload")
    st.caption("PDF (text-based), HTML or UTF-8 CSV · 32 MiB limit · Files and source metadata stay local.")
    active_chat = st.session_state.get("argus_active_chat")
    candidates = store.attachments(active_chat) if active_chat else []
    by_hash = {a["hash"]: a for a in candidates}
    with st.form("upload"):
        selected_attachment = st.selectbox("Or use a chat attachment", [None, *by_hash],
                                           format_func=lambda key: by_hash[key]["name"] if key else "Select a file")
        confirm_attachment = st.checkbox("Confirm permanent indexing of the selected chat attachment")
        file = st.file_uploader("Source file", type=["pdf", "html", "htm", "csv"])
        doc_id = st.text_input("Stable document ID", help="Lowercase letters, digits, hyphens or underscores.")
        title = st.text_input("Source title")
        issuer = st.text_input("Issuer")
        url = st.text_input("Original source URL")
        published = st.date_input("Publication date", value=None)
        family = st.text_input("Source family (event or revision group)")
        license_note = st.text_input("Access / license note")
        access = st.selectbox("Access", ["public", "local_only"])
        selector = st.text_input("HTML content selector (optional)")
        key = st.text_input("CSV unique key column (optional)")
        allowed = st.checkbox("I have permission to process this document locally.")
        submit = st.form_submit_button("Validate and index", type="primary")
    if submit:
        try:
            attached = None
            if selected_attachment:
                if not confirm_attachment or file is not None:
                    raise ValueError("Confirm the selected chat attachment and clear the separate file upload.")
                attached = store.attachment(active_chat, selected_attachment, raw=True)
            if (file is None and not attached) or published is None or not allowed:
                raise ValueError("Provide a file, publication date and permission confirmation.")
            if published > date.today():
                raise ValueError("Publication date must not be in the future.")
            fmt = attached["format"] if attached else Path(file.name).suffix.lower().lstrip(".")
            fmt = "html" if fmt == "htm" else fmt
            metadata = {"document_id": doc_id, "format": fmt, "title": title, "issuer": issuer,
                        "source_url": url, "publication_date": published, "retrieved_date": date.today(),
                        "source_family": family, "license": license_note, "access": access,
                        "html_selector": selector or None if fmt == "html" else None,
                        "csv_key": key or None if fmt == "csv" else None}
            from argus.embeddings import MiniLM
            with st.spinner("Validating, parsing and embedding the document…"):
                entry = store_upload(attached["bytes"] if attached else file.getvalue(), metadata, Path("artifacts/uploads"))
                result = with_models(lambda: Corpus(DATABASE).ingest(entry, model_resource(MiniLM, MODEL_CACHE)))
            st.success(f"Upload result: {result['status']} · Snapshot {result['snapshot']}")
            st.json(result)
            st.info("Select the new snapshot after reloading. A matching graph must be built separately; "
                    "previous graph generations are never substituted. The reviewed evaluation remains pinned to snapshot 41.")
        except Exception as exc:
            st.error(f"Upload not indexed: {exc}")

else:
    st.header("Measured development evaluation")
    st.warning("Development results only. Draft acceptance is not accuracy; private held-out evaluation is incomplete.")
    root = Path("artifacts/evaluation/fresh-development-01")
    for arm in ("baseline", "checked"):
        manifest = root / arm / "manifest.json"
        if not manifest.is_file():
            st.info(f"{arm.title()} evaluation not available locally.")
            continue
        try:
            info = json.loads(manifest.read_text())
            from argus.claim_ledger import digest
            records = []
            for rec in info["records"]:
                output = json.loads((manifest.parent / rec["file"]).read_text())
                if digest(output) != rec["output_sha256"]:
                    raise ValueError("Output hash differs from manifest")
                records.append({"case": rec["case_id"], "reason": output["reason"],
                                "seconds": output["elapsed_seconds"]})
            st.subheader(arm.title())
            st.caption(f"Frozen lock: {info['lock_sha256']}")
            st.dataframe(records, hide_index=True)
        except Exception as exc:
            st.error(f"Cannot display {arm} results: {exc}")
