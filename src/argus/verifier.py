"""Local, provisional natural language inference checks for cited drafts."""

import json
from datetime import date
from pathlib import Path
from typing import Protocol

from argus.corpus import Corpus
from argus.investigator import DraftInput

MODEL_ID = "cross-encoder/nli-deberta-v3-small"
MODEL_REVISION = "fa2804872c3b4bd748f38c0185cc85775361e735"
LABELS = {0: "contradiction", 1: "entailment", 2: "neutral"}


class ClaimJudge(Protocol):
    def predict(self, premise: str, hypothesis: str) -> str | None: ...


class DebertaNLI:
    def __init__(self, cache: Path, *, prepare: bool = False):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        options = {
            "revision": MODEL_REVISION,
            "cache_dir": str(cache),
            "local_files_only": not prepare,
            "trust_remote_code": False,
        }
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, **options)
        self.model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID, use_safetensors=True, **options)
        self.model.eval()
        if self.model.config.id2label != LABELS:
            raise ValueError("The NLI checkpoint label mapping differs from the expected labels.")
        self.max_tokens = min(self.tokenizer.model_max_length, self.model.config.max_position_embeddings)

    def predict(self, premise: str, hypothesis: str) -> str | None:
        import torch

        inputs = self.tokenizer(premise, hypothesis, truncation=False, return_tensors="pt", verbose=False)
        if inputs["input_ids"].shape[-1] > self.max_tokens:
            return None
        with torch.inference_mode():
            label = self.model(**inputs).logits.argmax(dim=-1).item()
        return LABELS[label]


def read_trace(path: Path) -> dict:
    with path.open(encoding="utf-8") as source:
        events = [json.loads(line) for line in source if line.strip()]
    if (len(events) < 2 or not isinstance(events[0], dict) or not isinstance(events[-1], dict)
            or events[0].get("event") != "start" or events[-1].get("event") != "result"
            or events[-1].get("reason") != "draft_accepted"):
        raise ValueError("Expected an ARGUS trace with an accepted draft.")
    return {**events[0], "report": events[-1]["report"]}


def source_for(corpus, citation, snapshot, as_of):
    source = corpus.inspect(citation["evidence_id"], snapshot=snapshot, as_of=as_of)
    start, end = citation["span_start"], citation["span_end"]
    if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(source["text"]):
        raise ValueError("Invalid source offsets in citation")
    if citation["text"] != source["text"][start:end] or citation["sha256"] != source["sha256"]:
        raise ValueError("Citation differs from its stored source passage")
    expected = {key: source[key] for key in ("document_id", "anchor")}
    expected.update({key: source["metadata"][key] for key in ("publication_date", "title", "source_url")})
    if any(citation.get(key) != value for key, value in expected.items()):
        raise ValueError("Citation provenance differs from its stored source")
    return source


def check_claims(result: dict, corpus: Corpus, judge: ClaimJudge) -> list[dict]:
    report = result["report"]
    if not isinstance(report, dict) or report.get("status") != "unverified_draft":
        raise ValueError("Expected an accepted ARGUS draft.")
    draft = DraftInput(findings=report["findings"], gaps=report["gaps"])
    if type(result.get("snapshot")) is not int:
        raise ValueError("Expected a pinned corpus snapshot in the draft.")
    snapshot = corpus.research_snapshot(result["snapshot"])
    as_of = date.fromisoformat(result["as_of"]) if result.get("as_of") else None
    evidence = {}
    for ref, citation in report["citations"].items():
        source_for(corpus, citation, snapshot, as_of)
        evidence[ref] = citation["text"]

    results = []
    for finding in draft.findings:
        assessments = []
        for ref in dict.fromkeys(finding.references):
            if ref not in evidence:
                raise ValueError(f"Citation {ref} is missing from this draft.")
            label = judge.predict(evidence[ref], finding.claim)
            assessments.append({"reference": ref, "label": label or "input_too_long"})
        labels = {item["label"] for item in assessments}
        if "input_too_long" in labels:
            status = "unassessed"
        elif {"entailment", "contradiction"} <= labels:
            status = "mixed_evidence"
        elif "contradiction" in labels:
            status = "textual_contradiction"
        elif "entailment" in labels:
            status = "textual_support"
        else:
            status = "insufficient_evidence"
        results.append({"claim": finding.claim, "status": status, "passages": assessments})
    return results
