"""Read-only capabilities exposed to the chief conversational agent."""
import asyncio
import hashlib
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from functools import lru_cache, partial
from threading import RLock
from time import monotonic
from typing import Annotated, Literal
from urllib.parse import urlsplit

from langchain_core.tools import tool
from pydantic import Field, StringConstraints

from argus.agent import RunStop
from argus.embeddings import MiniLM
from argus.ner import DistilBertNER
from argus.ranking import MiniLMReranker
from argus.unified_retrieval import retrieve_unified
from argus.verifier import DebertaNLI, MODEL_ID, MODEL_REVISION, source_for
from argus.web_search import BraveSearch, WebError, page_text, read_public_page, search_results, web_evidence
from argus.workspace import document_spans

Query = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=400)]
Claim = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=600)]
Reference = Annotated[int, Field(ge=1)]
References = Annotated[list[Reference], Field(min_length=1, max_length=4)]
WebLead = Annotated[str, StringConstraints(pattern=r"^W[1-9][0-9]*$")]
SmallCount = Annotated[int, Field(ge=1, le=5)]
NEURAL_LOCK = RLock()
IO_WORKERS = ThreadPoolExecutor(max_workers=2, thread_name_prefix="argus-io")


async def background(worker, *args):
    return await asyncio.get_running_loop().run_in_executor(IO_WORKERS, partial(worker, *args))


@lru_cache(maxsize=5)
def model_resource(factory, path):
    return factory(path)


def with_models(worker):
    # A timed-out UI request can leave a CPU inference finishing in its thread.
    # Serialize local model work, including the first load.
    with NEURAL_LOCK:
        return worker()


async def check_pairs(run, pairs, *, automatic=False):
    """Populate the turn's cache for exact claim and source combinations."""
    async with run.verification_lock:
        pending = {key: (text, key[0]) for key, text in pairs.items() if key not in run.checks}
        if not pending:
            return True
        if not automatic:
            if run.verifier_pairs + len(pending) > 16:
                return False
            run.verifier_pairs += len(pending)

        budget = min(12, run.limits.seconds - (monotonic() - run.started) - 0.1)
        deadline = monotonic() + budget

        def assess():
            if monotonic() >= deadline:
                raise TimeoutError
            judge = model_resource(DebertaNLI, run.model_cache)
            if monotonic() >= deadline:
                raise TimeoutError
            return judge.predict_pairs(pending.values())

        try:
            if budget <= 0:
                raise TimeoutError
            async with asyncio.timeout(budget):
                labels = await background(with_models, assess)
        except TimeoutError:
            labels = ["timed_out"] * len(pending)
        except Exception as exc:
            run.record("capability_error", tool="verify_claim", error_type=type(exc).__name__)
            labels = ["unavailable"] * len(pending)
        run.checks.update(zip(pending, (label or "input_too_long" for label in labels), strict=True))
        if automatic:
            run.record("final_claim_checks", returned=len(pending), model=MODEL_ID, revision=MODEL_REVISION)
        else:
            for key in pending:
                run.record("claim_check", ref=key[1], label=run.checks[key], model=MODEL_ID, revision=MODEL_REVISION)
        return True


def narrow_cutoff(cutoff, requested):
    if requested is None:
        return cutoff
    chosen = date.fromisoformat(requested)
    return min(cutoff, chosen) if cutoff else chosen


def local_source(run, citation, cutoff):
    original = source_for(run.corpus, citation, run.snapshot, cutoff)
    return {**citation, "origin": "local", "issuer": original["metadata"]["issuer"],
            "snapshot": run.snapshot, "cutoff": cutoff.isoformat() if cutoff else None}


def abbreviated(citation, number):
    fields = ("origin", "title", "issuer", "publication_date", "anchor", "text")
    return {"ref": number, **{k: citation[k] for k in fields}}


def register(run, citation):
    run.check_open()
    number = run.store.register(run.chat, citation)
    run.seen_sources.add(number)
    return abbreviated(citation, number)


def checked_source(run, reference):
    source = run.store.source(run.chat, reference)
    if not source or reference not in run.seen_sources:
        raise ValueError(f"Evidence {reference} must be opened or returned in this turn")
    if run.cutoff and (not source["publication_date"] or source["publication_date"] > run.cutoff.isoformat()):
        raise ValueError("Evidence is outside the publication cutoff")
    if source["origin"] == "local":
        if run.corpus is None:
            raise ValueError("Local corpus unavailable")
        source_for(run.corpus, source, run.snapshot, run.cutoff)
    else:
        if hashlib.sha256(source["text"].encode()).hexdigest() != source["excerpt_sha256"]:
            raise ValueError("Stored source excerpt changed")
        if source["origin"] == "attachment":
            attachment = run.store.attachment(run.chat, source["sha256"])
            spans = attachment["spans"] if attachment else []
            span = next((item for item in spans if item["anchor"] == source["anchor"]), None)
            start, end = source["span_start"], source["span_end"]
            if not span or not 0 <= start < end <= len(span["text"]) or span["text"][start:end] != source["text"]:
                raise ValueError("The attachment citation differs from its stored passage")
    return source


def fetched(run, source):
    return register(run, {**source, "excerpt_sha256": hashlib.sha256(source["text"].encode()).hexdigest()})


def attachment_evidence(attachment, span, start, end):
    return {"origin": "attachment", "issuer": "Conversation attachment", "title": attachment["name"],
            "publication_date": None, "source_url": None, "sha256": attachment["hash"],
            "evidence_id": hashlib.sha256((attachment["hash"] + span["anchor"]).encode()).hexdigest(),
            "anchor": span["anchor"], "span_start": start, "span_end": end,
            "text": span["text"][start:end]}


def build_tools(run):
    def begin(name):
        run.check_open()
        run.research_attempted = True
        run.record("capability", tool=name)

    @tool
    async def search_local(query: Query, method: Literal["bm25", "dense", "hybrid"] = "bm25",
                           candidate_k: Annotated[int, Field(ge=1, le=40)] = 16,
                           top_k: SmallCount = 3, rerank: bool = True,
                           document_id: str | None = None,
                           source_format: Literal["pdf", "html", "csv"] | None = None,
                           published_before: str | None = None,
                           context_chars: Annotated[int, Field(ge=0, le=400)] = 100) -> dict:
        """Search indexed documents. Choose bm25 for exact terms, dense for meaning, or hybrid for both. Add optional document, date or format filters. Search for alternate wording or counterevidence when useful."""
        begin("search_local")
        if run.corpus is None:
            return {"status": "local_corpus_unavailable"}
        try:
            cutoff = narrow_cutoff(run.cutoff, published_before)
            methods = ["bm25", "dense"] if method == "hybrid" else [method]
            key = (query.casefold(), tuple(sorted(methods)), candidate_k, top_k, rerank, document_id,
                   source_format, cutoff, context_chars)
            if key in run.searches:
                return {"status": "repeated_search", "hint": "Use the earlier hits or refine the search."}
            run.searches.add(key)
            def retrieve():
                result = retrieve_unified(run.corpus, query, snapshot=run.snapshot, as_of=cutoff,
                                          source_format=source_format, methods=methods, document_id=document_id,
                                          candidate_k=candidate_k, top_k=top_k, context_chars=context_chars,
                                          encoder=model_resource(MiniLM, run.model_cache) if "dense" in methods else None,
                                          reranker=model_resource(MiniLMReranker, run.model_cache) if rerank else None)
                return [local_source(run, hit, cutoff) for hit in result["hits"]]
            hits = await background(with_models, retrieve)
            answer = [register(run, hit) for hit in hits]
            run.record("local_search", methods=methods, query=query, hits=[a["ref"] for a in answer],
                       rerank=rerank, candidate_k=candidate_k, returned=len(answer), document_id=document_id)
            return {"status": "found" if answer else "no_matches", "hits": answer}
        except Exception as exc:
            if isinstance(exc, RunStop):
                raise
            return run.problem("search_local", exc)

    @tool
    async def read_evidence(ref: Reference, context_chars: Annotated[int, Field(ge=0, le=400)] = 0) -> dict:
        """Reopen an earlier numbered citation. Optionally request nearby exact text from the same local source span."""
        begin("read_evidence")
        source = run.store.source(run.chat, ref)
        if not source or source["origin"] not in run.allowed_origins:
            return {"status": "source_unavailable"}
        try:
            if run.cutoff and (not source["publication_date"] or source["publication_date"] > run.cutoff.isoformat()):
                return {"status": "outside_publication_cutoff"}
            if source["origin"] == "local":
                if run.corpus is None:
                    return {"status": "local_corpus_unavailable"}
                original = source_for(run.corpus, source, run.snapshot, run.cutoff)
                if context_chars:
                    start = max(0, source["span_start"] - context_chars)
                    end = min(len(original["text"]), source["span_end"] + context_chars)
                    source = {**source, "span_start": start, "span_end": end, "text": original["text"][start:end]}
                    return {"status": "found", "source": register(run, source)}
            run.seen_sources.add(ref)
            return {"status": "found", "source": abbreviated(checked_source(run, ref), ref)}
        except Exception as exc:
            if isinstance(exc, RunStop):
                raise
            return run.problem("read_evidence", exc)

    @tool
    async def inspect_document(document_id: Query, anchor: str | None = None,
                               offset: Annotated[int, Field(ge=0)] = 0) -> dict:
        """List canonical anchors in a retrieved document, or open up to 1,200 characters at a specific anchor and offset."""
        begin("inspect_document")
        if run.corpus is None:
            return {"status": "local_corpus_unavailable"}
        spans = document_spans(run.corpus, run.snapshot, document_id, run.cutoff)
        if anchor is None:
            return {"anchors": spans[offset:offset + 18], "has_more": len(spans) > offset + 18}
        match = next((span for span in spans if span["anchor"] == anchor), None)
        if match is None:
            return {"status": "unknown_anchor"}
        original = run.corpus.inspect(match["evidence_id"], snapshot=run.snapshot, as_of=run.cutoff)
        excerpt = original["text"][offset:offset + 1200]
        if not excerpt:
            return {"status": "offset_outside_passage"}
        meta = original["metadata"]
        citation = {**original, **{k: meta[k] for k in ("title", "source_url", "publication_date")},
                    "span_start": offset, "span_end": offset + len(excerpt), "text": excerpt}
        citation.pop("metadata", None)
        return {"source": register(run, local_source(run, citation, run.cutoff)),
                "has_more": offset + len(excerpt) < len(original["text"])}

    @tool
    async def search_relationships(seed: Query, target: Query | None = None,
                                   depth: Annotated[int, Field(ge=1, le=3)] = 2,
                                   limit: Annotated[int, Field(ge=1, le=3)] = 2,
                                   published_before: str | None = None) -> dict:
        """Traverse extracted relationship candidates starting at a named entity, optionally toward a target. Each edge has evidence and direction. Paths alone do not prove ownership, shipments or causation."""
        begin("search_relationships")
        if run.graph is None:
            return {"status": "matching_graph_unavailable"}
        try:
            cutoff = narrow_cutoff(run.cutoff, published_before)
            result = run.graph.search(seed, target=target, depth=depth, limit=limit, as_of=cutoff)
            paths = []
            for path in result["paths"]:
                steps = []
                for item in path["steps"]:
                    edge = item["assertion"]
                    fields = ("subject", "predicate", "object", "polarity", "modality", "time_text")
                    steps.append({**{k: edge[k] for k in fields}, "forward": item["forward"],
                                  "source": register(run, local_source(run, edge["source"], cutoff))})
                paths.append({"entities": path["entities"], "steps": steps})
            run.record("graph_search", seed=seed, target=target, depth=depth, paths=len(paths))
            return {"status": result["status"], "paths": paths}
        except Exception as exc:
            if isinstance(exc, RunStop):
                raise
            return run.problem("search_relationships", exc)

    @tool
    async def inspect_attachment(attachment_id: str | None = None, segment: Annotated[int, Field(ge=0)] = 0,
                                 offset: Annotated[int, Field(ge=0)] = 0,
                                 count: Annotated[int, Field(ge=1, le=3)] = 3) -> dict:
        """List chat attachments or read up to three consecutive segments (pages, sections or CSV rows). Check total segments before claiming all the file is covered."""
        begin("inspect_attachment")
        if run.cutoff:
            return {"status": "attachment_publication_date_unknown_under_cutoff"}
        if attachment_id is None:
            return {"attachments": run.store.attachments(run.chat)[:10]}
        attachment = run.store.attachment(run.chat, attachment_id)
        if not attachment or segment >= len(attachment["spans"]):
            return {"status": "unknown_attachment_or_segment"}
        sources = []
        subset = attachment["spans"][segment:segment + (1 if offset else count)]
        for index, span in enumerate(subset, segment):
            end = min(len(span["text"]), offset + (1300 if len(subset) == 1 else 600))
            if offset >= end:
                return {"status": "offset_outside_passage"}
            source = fetched(run, attachment_evidence(attachment, span, offset, end))
            run.record("attachment_read", ref=source["ref"], segment=index)
            sources.append({**source, "segment": index, "more_text": end < len(span["text"])})
        return {"sources": sources, "segments": len(attachment["spans"]),
                "next_segment": segment + len(subset) if segment + len(subset) < len(attachment["spans"]) else None}

    @tool
    async def search_web(query: Query, limit: Annotated[int, Field(ge=1, le=4)] = 3,
                         published_before: str | None = None) -> dict:
        """Find public sources. Send only public search terms. Open any W-prefixed leads with read_web_source before using them as evidence."""
        begin("search_web")
        if not run.provider:
            run.record("web_unavailable")
            return {"status": "web_provider_unconfigured"}
        try:
            cutoff = narrow_cutoff(run.cutoff, published_before)
            key = ("web", query.casefold(), limit, cutoff)
            if key in run.web_cache:
                return run.web_cache[key]
            if run.web_calls >= run.web_limit:
                return {"status": "web_budget"}
            run.web_calls += 1
            run.record("web_request", operation="search", number=run.web_calls)
            sources = await background(search_results, run.provider, query, limit, cutoff)
            run.check_open()
            day = cutoff.isoformat() if cutoff else None
            if isinstance(run.provider, BraveSearch):
                leads = []
                for source in sources:
                    ref = f"W{len(run.web_leads) + 1}"
                    url = source["source_url"]
                    run.web_leads[ref] = {"source_url": url, "cutoff": day}
                    leads.append({"ref": ref, "title": source["title"], "publisher_host": urlsplit(url).hostname})
                result = {"status": "leads_found" if leads else "no_eligible_results", "leads": leads,
                          "cutoff": day, "hint": "Open a W ref with read_web_source. You can pass other relevant W refs in alternatives."}
                run.record("web_leads_found", returned=len(leads))
            else:
                hits = [fetched(run, {**source, "cutoff": day}) for source in sources]
                result = {"status": "found" if hits else "no_eligible_results", "hits": hits, "cutoff": day}
                run.record("web_results", references=[item["ref"] for item in hits])
            run.web_cache[key] = result
            return result
        except (ValueError, OSError) as exc:
            if isinstance(exc, RunStop):
                raise
            return run.problem("search_web", exc)

    async def read_publisher_excerpt(ref, offset, cutoff):
        try:
            source = run.web_leads.get(ref) if isinstance(ref, str) else checked_source(run, ref)
            if source is None:
                return {"status": "unknown_web_lead", "hint": "Choose a lead returned by search_web this turn."}
            if isinstance(ref, int) and source["origin"] != "web":
                return {"status": "not_a_web_reference"}
            url = source["source_url"]
            if url in run.page_failures:
                return run.page_failures[url]
            if url not in run.page_cache:
                if run.web_calls >= run.web_limit:
                    return {"status": "web_budget"}
                run.web_calls += 1
                run.record("web_request", operation="page", number=run.web_calls)
                try:
                    final_url, raw, content_type = await background(read_public_page, url)
                    title, publisher, day, text = page_text(raw, content_type)
                    if not text:
                        raise WebError("No accessible text on the page")
                except WebError as exc:
                    failure = run.problem("read_web_source", exc)
                    run.page_failures[url] = failure
                    return failure
                run.page_cache[url] = (final_url, title, publisher, day, text[:122000])
            final_url, title, publisher, day, text = run.page_cache[url]
            # A search-engine date does not date the current body of a page.
            cutoff = narrow_cutoff(cutoff, source.get("cutoff"))
            if cutoff and (not day or day > cutoff.isoformat()):
                return {"status": "page_date_unknown_or_outside_publication_cutoff"}
            excerpt = text[offset:offset + 1500]
            if not excerpt:
                return {"status": "offset_outside_page"}
            item = web_evidence(final_url, title or source.get("title") or urlsplit(final_url).hostname, publisher, day,
                                run.started_at, excerpt, kind=f"page text at {offset}")
            evidence = fetched(run, {**item, "cutoff": cutoff.isoformat() if cutoff else None})
            run.record("web_source_read", ref=evidence["ref"])
            return {"source": evidence, "opened_ref": ref, "has_more": offset + len(excerpt) < len(text)}
        except (ValueError, OSError) as exc:
            if isinstance(exc, RunStop):
                raise
            return run.problem("read_web_source", exc)

    @tool
    async def read_web_source(
        ref: Reference | WebLead,
        offset: Annotated[int, Field(ge=0, le=120000)] = 0,
        alternatives: Annotated[list[WebLead], Field(max_length=2)] | None = None,
    ) -> dict:
        """Open an observed web ref and return a numeric citation. Supply up to two relevant W refs in alternatives to try if the first page is blocked or slow. The first readable page wins."""
        begin("read_web_source")
        primary = run.web_leads.get(ref) if isinstance(ref, str) else run.store.source(run.chat, ref)
        cutoff = narrow_cutoff(run.cutoff, primary.get("cutoff") if primary else None)
        attempts = []
        for choice in dict.fromkeys([ref, *(alternatives or [])]):
            result = await read_publisher_excerpt(choice, offset if choice == ref else 0, cutoff)
            if "source" in result or result["status"] == "web_budget":
                return result
            attempts.append({"ref": choice, **result})
        return {"status": "no_readable_source", "attempts": attempts,
                "hint": "Try a different publisher if budget remains. Otherwise submit the findings you can cite and a gap for the rest."}

    @tool
    async def verify_claim(claim: Claim, refs: References) -> dict:
        """Check atomic claim support with independent DeBERTa against exact cited excerpts. Interpret labels provisionally, compare scope and seek better evidence or revise when needed."""
        begin("verify_claim")
        try:
            pairs = {(claim, ref): checked_source(run, ref)["text"] for ref in dict.fromkeys(refs)}
        except ValueError as exc:
            return run.problem("verify_claim", exc)
        if not await check_pairs(run, pairs):
            return {"status": "verification_budget"}
        return {"status": "provisional", "predictions": [{"ref": key[1], "label": run.checks[key]} for key in pairs],
                "note": "Check roles, periods, units and joint support yourself."}

    @tool
    async def compare_evidence(first: Reference, second: Reference, proposition: Claim) -> dict:
        """Compare two sources against a specific proposition. Then decide whether entity, scope, period, units, modality or revisions explain differences. NLI disagreement is provisional."""
        begin("compare_evidence")
        if first == second:
            return {"status": "select_two_distinct_sources"}
        comparison = await verify_claim.coroutine(proposition, [first, second])
        if "predictions" in comparison:
            run.record("comparison", refs=[first, second])
        return comparison

    @tool
    async def extract_entities(ref: Reference) -> dict:
        """Extract named entities from an observed source passage with the installed DistilBERT checkpoint."""
        begin("extract_entities")
        try:
            source = checked_source(run, ref)
            entities = await background(with_models, lambda: model_resource(
                DistilBertNER, run.model_cache).mentions(source["text"]))
            return {"entities": entities}
        except Exception as exc:
            if isinstance(exc, RunStop):
                raise
            return run.problem("extract_entities", exc)

    @tool
    def review_history(before: int | None = None) -> dict:
        """Recover older conversation turns when names, dates or citations are missing from recent context. History is context, not evidence."""
        rows = run.store.messages(run.chat, limit=6, before=before or run.history_before)
        return {"messages": [{"id": row["id"], "role": row["role"], "text": row["text"][:450]} for row in rows]}

    @tool
    def remember_context(summary: Annotated[str, StringConstraints(max_length=1000)]) -> dict:
        """Save a compact conversation recap for long chats. Preserve named entities, dates, source numbers, disputes and uncertainty. Summarize context without turning prior answers into evidence."""
        run.memory = summary.strip()
        return {"status": "memory_updated"}

    tools = [review_history, remember_context] if run.has_history else []
    if "local" in run.allowed_origins:
        tools.extend([search_local, inspect_document, search_relationships])
    if "attachment" in run.allowed_origins and run.attachment_names:
        tools.append(inspect_attachment)
    if "web" in run.allowed_origins:
        tools.extend([search_web, read_web_source])
    if run.allowed_origins:
        tools.extend([read_evidence, extract_entities])
        if run.verify:
            tools.extend([verify_claim, compare_evidence])
        tools.append(run.submission())
    return tools
