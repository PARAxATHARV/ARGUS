"""Reproducible development checks against answer-bearing source passages."""

import unicodedata
from datetime import date
from pathlib import Path
from statistics import mean
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from argus.corpus import Corpus
from argus.embeddings import Encoder
from argus.ranking import STRATEGIES, PassageReranker, retrieve_strategies


class EvidenceMatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document: str = Field(min_length=1)
    terms: list[Annotated[str, Field(min_length=1)]] = Field(min_length=1)


class DevelopmentCheck(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    as_of: date | None = None
    required: list[Annotated[list[EvidenceMatch], Field(min_length=1)]] = Field(min_length=1)


def load_checks(path: Path) -> list[DevelopmentCheck]:
    checks = [DevelopmentCheck.model_validate_json(line) for line in path.read_text(encoding="utf-8").splitlines()
              if line.strip()]
    if not checks or len({check.case_id for check in checks}) != len(checks):
        raise ValueError("Development checks require at least one case and unique case IDs.")
    return checks


def normalized(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def evidence_group_ranks(check: DevelopmentCheck, hits: list[dict]) -> list[int | None]:
    texts = [(hit["document_id"], normalized(hit["text"]), hit["rank"]) for hit in hits]
    ranks = []
    for alternatives in check.required:
        matching_ranks = [
            rank for doc, text, rank in texts if any(
                item.document == doc and all(normalized(term) in text for term in item.terms)
                for item in alternatives
            )
        ]
        ranks.append(min(matching_ranks, default=None))
    return ranks


def evaluate_retrieval(corpus: Corpus, checks: list[DevelopmentCheck], *, encoder: Encoder,
                       reranker: PassageReranker, snapshot: int | None, top_k: int, candidate_k: int) -> dict:
    pinned = corpus.research_snapshot(snapshot)
    rows = []
    for check in checks:
        methods = {}
        for result in retrieve_strategies(
            corpus, check.question, STRATEGIES, encoder=encoder, reranker=reranker, snapshot=pinned,
            as_of=check.as_of, top_k=top_k, candidate_k=candidate_k, deduplicate_baselines=True,
        ):
            ranks = evidence_group_ranks(check, result["hits"])
            methods[result["strategy"]] = {
                "evidence_ranks": ranks,
                "coverage": sum(rank is not None for rank in ranks) / len(ranks),
                "complete": all(rank is not None for rank in ranks),
                "documents": [hit["document_id"] for hit in result["hits"]],
            }
        rows.append({"case_id": check.case_id, "results": methods})
    summary = {strategy: {
        "complete_cases": sum(row["results"][strategy]["complete"] for row in rows),
        "mean_evidence_coverage": mean(row["results"][strategy]["coverage"] for row in rows),
    } for strategy in STRATEGIES}
    return {"snapshot": pinned, "split": "development", "cases": len(rows), "top_k": top_k,
            "candidate_depth": max(top_k, candidate_k), "result_unit": "distinct_evidence_span",
            "summary": summary, "results": rows}
