"""Live provisional verification; no BMW fact release without validated policy."""
import asyncio
from copy import deepcopy
from dataclasses import dataclass, field
from functools import cached_property
from time import monotonic
from typing import Annotated, Literal

from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from argus.claim_ledger import digest
from argus.investigator import DraftInput, Finding, InvestigationRun, Reference, Gap
from argus.verifier import DebertaNLI, MODEL_ID, MODEL_REVISION, source_for

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=450)]
FacetID = Annotated[str, StringConstraints(pattern=r"^F[1-9][0-9]?$")]
POLICY_VERSION = "provisional-no-release-v1"
CHECKED_POLICY = (
    " Propose a short revisable list of requested facts using update_facets when helpful. "
    "A facet is an explicit requested role or qualifier, or necessary premise, not a new task. "
    "Use only observed references. Facet states are your provisional observations. "
    "Submit atomic findings and gaps; the independent checker may return unresolved facets and "
    "passage assessments. Choose a focused follow-up, a revised claim or abstain, within the "
    "same remaining budget. Do not treat aliases or alternative spellings as distinct "
    "parties without evidence; for any joint relationship identify the requested party and roles "
    "from the text. Do not treat an NLI label as truth. At most one repair cycle."
)


class Facet(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    facet_id: FacetID
    requested: Text
    state: Literal["open", "supported", "disputed", "unresolved"]
    references: list[Reference] = Field(max_length=8)
    depends_on: list[FacetID] = Field(max_length=6)


class FacetInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    facets: list[Facet] = Field(min_length=1, max_length=8)


class LinkedFinding(Finding):
    facet_id: FacetID


class CheckedDraftInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    findings: list[LinkedFinding] = Field(max_length=6)
    gaps: list[Gap] = Field(max_length=4)


class Prediction(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    passage_id: str
    reference: Reference
    label: Literal["entailment", "contradiction", "neutral", "unassessed"]
    premise: str
    elapsed_ms: int


def passage_id(citation):
    return digest({k: citation[k] for k in (
        "evidence_id", "document_id", "sha256", "anchor", "span_start", "span_end", "text"
    )})


def acyclic(facets):
    links = {f.facet_id: f.depends_on for f in facets}
    def visit(key, ancestors):
        if key in ancestors or key not in links:
            return False
        return all(visit(dep, ancestors | {key}) for dep in links[key])
    return len(links) == len(facets) and all(visit(k, set()) for k in links)


@dataclass
class CheckedRun(InvestigationRun):
    facets: dict = field(default_factory=dict)
    observed_passages: dict = field(default_factory=dict)
    proposals: list = field(default_factory=list)
    verifier_pairs: int = 0
    completion_reason = "checked_assessment_closed"

    @cached_property
    def judge(self):
        return DebertaNLI(self.model_cache)

    def remaining(self):
        return {"model_calls": max(0, self.limits.model_calls - self.model_calls),
                "tool_calls": max(0, self.limits.tool_calls - self.tool_calls),
                "seconds": max(0, round(self.limits.seconds - (monotonic() - self.started), 2))}

    def remember(self, ref):
        citation = self.evidence[ref]
        identifier = passage_id(citation)
        self.observed_passages.setdefault(identifier, deepcopy(citation))
        return identifier

    def register_evidence(self, hit):
        ref = super().register_evidence(hit)
        self.remember(ref)
        return ref

    async def read(self, reference):
        result = await super().read(reference)
        if reference in self.evidence and result.get("status") == "found":
            result["passage_id"] = self.remember(reference)
        return result

    async def search_unified(self, *args, **kwargs):
        result = await super().search_unified(*args, **kwargs)
        for hit in result.get("hits", []):
            hit["passage_id"] = self.remember(hit["reference"])
        return result

    def update_facets(self, request):
        self.check_open()
        if not acyclic(request.facets):
            return {"status": "rejected", "reason": "unknown or cyclic facet dependency"}
        if any(not set(f.references) <= self.evidence.keys() for f in request.facets):
            return {"status": "rejected", "reason": "unseen reference"}
        self.facets = {f.facet_id: {**f.model_dump(),
                       "passage_ids": [self.remember(ref) for ref in f.references]} for f in request.facets}
        self.record("facets_updated", facets=deepcopy(self.facets))
        return {"status": "provisional_facets_recorded", "facets": self.facets}

    def submit(self, draft):
        # The inherited legacy submission and recovery paths cannot publish or close this run.
        raise ValueError("Checked investigations require checked submission")

    async def propose(self, draft):
        self.check_open()
        if len(self.proposals) >= 2:
            return {"status": "rejected", "reason": "repair limit"}
        refs = {ref for f in draft.findings for ref in f.references}
        if not refs <= self.evidence.keys() or (not draft.findings and not draft.gaps):
            return {"status": "rejected", "reason": "unseen reference or empty draft"}
        if any(f.facet_id not in self.facets for f in draft.findings):
            return {"status": "rejected", "reason": "record requested facets before citing findings"}
        citations = {ref: deepcopy(self.evidence[ref]) for ref in sorted(refs)}
        try:
            for citation in citations.values():
                source_for(self.corpus, citation, self.snapshot, self.as_of)
        except (ValueError, KeyError) as exc:
            self.record("report_rejected", errors=["invalid provenance"])
            return {"status": "rejected", "reason": "invalid provenance"}
        entry = {"draft": draft.model_dump(), "citations": citations,
                 "facets": deepcopy(self.facets), "claims": [], "status": "checking"}
        self.proposals.append(entry)
        self.record("draft_proposed", ordinal=len(self.proposals), draft_sha256=digest(entry["draft"]),
                    passages={r: passage_id(c) for r, c in citations.items()})
        try:
            for finding in draft.findings:
                identifiers = [passage_id(citations[r]) for r in dict.fromkeys(finding.references)]
                claim = {"claim_id": digest({"snapshot": self.snapshot, "claim": finding.claim,
                         "facet": finding.facet_id, "passages": identifiers}),
                         "claim": finding.claim, "facet_id": finding.facet_id,
                         "references": finding.references, "passage_ids": identifiers,
                         "predictions": [], "status": "unassessed"}
                entry["claims"].append(claim)
                for ref in dict.fromkeys(finding.references):
                    self.check_open()
                    citation = citations[ref]
                    premise = "Source title: " + citation["title"] + "\nPublication date: " + str(citation["publication_date"]) + "\n" + citation["text"]
                    start = monotonic()
                    self.verifier_pairs += 1
                    self.record("verification_pair_started", claim_id=claim["claim_id"], passage_id=passage_id(citation))
                    label = await asyncio.to_thread(lambda: self.judge.predict(premise, finding.claim))
                    self.check_open()
                    prediction = Prediction(passage_id=passage_id(citation), reference=ref,
                                            label=label or "unassessed", premise=premise,
                                            elapsed_ms=round((monotonic()-start)*1000))
                    claim["predictions"].append(prediction.model_dump())
                    self.record("verification_pair", claim_id=claim["claim_id"], passage_id=prediction.passage_id,
                                label=prediction.label, elapsed_ms=prediction.elapsed_ms)
                labels = {p["label"] for p in claim["predictions"]}
                claim["status"] = ("unassessed" if "unassessed" in labels else
                                   "mixed_evidence" if {"entailment", "contradiction"} <= labels else
                                   "textual_contradiction" if "contradiction" in labels else
                                   "textual_support" if "entailment" in labels else "insufficient_evidence")
            entry["status"] = "assessed"
        except asyncio.CancelledError:
            entry["status"] = "interrupted"
            raise
        except Exception as exc:
            from argus.agent import RunStop
            entry["status"] = "verification_unavailable"
            if isinstance(exc, RunStop):
                raise
            self.record("verification_failed", error_type=type(exc).__name__)
            self.close("verification_unavailable")
            return {"status": "closed", "reason": "verification_unavailable"}
        unresolved = [{"facet_id": c["facet_id"], "claim_id": c["claim_id"], "status": c["status"],
                       "references": c["references"]} for c in entry["claims"] if c["status"] != "textual_support"]
        represented = {c["facet_id"] for c in entry["claims"]}
        unresolved += [{"facet_id": fid, "status": "missing_proposition", "references": facet["references"]}
                       for fid, facet in self.facets.items() if fid not in represented]
        remaining = self.remaining()
        if (unresolved and len(self.proposals) == 1 and not self.submission_only
                and remaining["model_calls"] >= 2 and remaining["tool_calls"] >= 2 and remaining["seconds"] > 15):
            self.record("verification_feedback", unresolved=unresolved, remaining=remaining)
            return {"status": "repair_requested", "unresolved": unresolved, "remaining": remaining,
                    "instruction": "Choose targeted evidence search, revised atomic claims or explicit gaps. One repair remains."}
        self.close("assessment_complete" if not unresolved else "unresolved_after_check")
        return {"status": "closed", "reason": self.report["assessment_reason"]}

    def close(self, reason):
        if self.report is not None:
            return
        # The policy is intentionally closed until the documented BMW validation gate passes.
        latest = self.proposals[-1] if self.proposals else None
        payload = {"schema": "argus-checked-report-v1", "status": "abstained",
                   "assessment_reason": reason, "supported_facts": [], "conflicts": [], "inferences": [],
                   "gaps": list(latest["draft"]["gaps"]) if latest else [],
                   "uncertainty": ["BMW publication policy not independently validated; all candidate claims withheld."],
                   "cited_evidence": deepcopy(latest["citations"]) if latest else {},
                   "provisional_claims": deepcopy(latest["claims"]) if latest else [],
                   "facets": deepcopy(self.facets), "observed_passages": deepcopy(self.observed_passages),
                   "verification_history": deepcopy(self.proposals), "verifier_pairs": self.verifier_pairs,
                   "run_id": self.run_id, "snapshot": self.snapshot,
                   "as_of": self.as_of.isoformat() if self.as_of else None,
                   "graph_generation": self.graph.generation if self.graph else None,
                   "policy": POLICY_VERSION, "verifier": {"model": MODEL_ID, "revision": MODEL_REVISION}}
        self.report = {**payload, "audit_sha256": digest(payload)}
        self.record("checked_report_closed", reason=reason, audit_sha256=self.report["audit_sha256"])


def checked_tools(run, base_tools):
    @tool(args_schema=FacetInput)
    async def update_facets(facets: list[Facet]) -> dict:
        """Record a short revisable list of explicit requested facts or necessary premises and their provisional state."""
        return run.update_facets(FacetInput(facets=facets))

    @tool(args_schema=CheckedDraftInput)
    async def submit_report(findings: list[LinkedFinding], gaps: list[Gap]) -> dict:
        """Propose atomic cited findings linked to recorded facets, and explicit gaps. Independent verification may request repair."""
        return await run.propose(CheckedDraftInput(findings=findings, gaps=gaps))

    from argus.investigator import explain_validation_error
    for item in (update_facets, submit_report):
        item.handle_validation_error = explain_validation_error
    return [t for t in base_tools if t.name != "submit_report"] + [update_facets, submit_report]
