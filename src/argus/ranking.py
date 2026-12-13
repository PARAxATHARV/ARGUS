"""Reciprocal rank fusion and a local passage relevance reranker."""

import math
from datetime import date
from pathlib import Path
from typing import Protocol

from argus.corpus import Corpus
from argus.embeddings import Encoder

MODEL_ID = "cross-encoder/ms-marco-MiniLM-L6-v2"
MODEL_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
RRF_K = 60
DEFAULT_CANDIDATE_K = 20
STRATEGIES = ("bm25", "dense", "rrf", "rerank")


class PassageReranker(Protocol):
    key: str

    def scores(self, query: str, passages: list[str]) -> list[float | None]: ...


class MiniLMReranker:
    key = f"{MODEL_ID}@{MODEL_REVISION}"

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
        self.max_tokens = min(self.tokenizer.model_max_length, self.model.config.max_position_embeddings)
        if self.model.config.num_labels != 1:
            raise ValueError("The reranker must return one relevance logit per pair.")

    def scores(self, query: str, passages: list[str]) -> list[float | None]:
        import torch

        if not passages:
            return []
        encoded = self.tokenizer([query] * len(passages), passages, truncation=False, verbose=False)
        eligible = [i for i, ids in enumerate(encoded["input_ids"]) if len(ids) <= self.max_tokens]
        scores: list[float | None] = [None] * len(passages)
        for offset in range(0, len(eligible), 8):
            batch = eligible[offset:offset + 8]
            inputs = self.tokenizer.pad(
                [{field: values[i] for field, values in encoded.items()} for i in batch],
                padding=True, return_tensors="pt",
            )
            with torch.inference_mode():
                logits = self.model(**inputs).logits.flatten().tolist()
            for i, logit in zip(batch, logits, strict=True):
                scores[i] = logit if math.isfinite(logit) else None
        return scores


def reciprocal_rank_fusion(rankings: dict[str, list[dict]], *, k: int = RRF_K) -> list[dict]:
    if k < 1:
        raise ValueError("The RRF rank constant must be positive.")
    candidates = {}
    for strategy, hits in rankings.items():
        for rank, hit in enumerate(hits, start=1):
            item = candidates.setdefault(hit["chunk_id"], {**hit, "retriever_ranks": {}, "rrf_score": 0.0})
            if strategy not in item["retriever_ranks"]:
                item["retriever_ranks"][strategy] = rank
                item["rrf_score"] += 1 / (k + rank)
    ordered = sorted(candidates.values(), key=lambda item: (-item["rrf_score"], item["chunk_id"]))
    return [{**item, "rank": rank, "score": item["rrf_score"]} for rank, item in enumerate(ordered, start=1)]


def rerank_passages(query: str, passages: list[dict], reranker: PassageReranker) -> list[dict]:
    scores = reranker.scores(query, [hit["text"] for hit in passages])
    scored = [{**hit, "relevance_logit": score} for hit, score in zip(passages, scores, strict=True)]
    # Stable sorting preserves the input ranking for ties and unscored pairs.
    return sorted(scored, key=lambda hit: (hit["relevance_logit"] is None, -(hit["relevance_logit"] or 0)))


def distinct_evidence(hits: list[dict], top_k: int) -> list[dict]:
    sources = {}
    for hit in hits:
        sources.setdefault(hit["evidence_id"], hit)
    return [{**hit, "rank": rank} for rank, hit in enumerate(list(sources.values())[:top_k], start=1)]


def retrieve_strategies(
    corpus: Corpus, question: str, strategies: tuple[str, ...], *, encoder: Encoder | None = None,
    reranker: PassageReranker | None = None, top_k: int = 5, candidate_k: int = DEFAULT_CANDIDATE_K,
    snapshot: int | None = None, as_of: date | None = None, deduplicate_baselines: bool = False,
    source_format: str | None = None,
) -> list[dict]:
    if not strategies or set(strategies) - set(STRATEGIES) or len(strategies) != len(set(strategies)):
        raise ValueError("Choose distinct strategies from bm25, dense, rrf, rerank.")
    if not 1 <= top_k <= 100 or not 1 <= candidate_k <= 100:
        raise ValueError("Top-k and candidate depth must be between 1 and 100.")
    if "rerank" in strategies and reranker is None:
        raise ValueError("Reranking requires the local relevance model.")

    fusion = "rrf" in strategies or "rerank" in strategies
    depth = max(top_k, candidate_k) if fusion or deduplicate_baselines else top_k
    results = {}
    for strategy in ("bm25", "dense"):
        if fusion or strategy in strategies:
            scope = {"source_format": source_format} if source_format is not None else {}
            result = corpus.retrieve(question, strategy, encoder=encoder, top_k=depth,
                                     snapshot=snapshot, as_of=as_of, **scope)
            snapshot = result["snapshot"]
            results[strategy] = result
    if fusion:
        fused = reciprocal_rank_fusion({name: result["hits"] for name, result in results.items()})
        info = {"snapshot": snapshot, "candidate_depth": depth, "candidate_count": len(fused), "rrf_k": RRF_K}
        results["rrf"] = {**info, "strategy": "rrf", "hits": distinct_evidence(fused, top_k)}
        if "rerank" in strategies:
            ranked = rerank_passages(question, fused, reranker)
            results["rerank"] = {**info, "strategy": "rerank", "reranker": reranker.key,
                                 "unscored_pairs": sum(hit["relevance_logit"] is None for hit in ranked),
                                 "hits": distinct_evidence([{**hit, "score": hit["relevance_logit"]}
                                                            for hit in ranked], top_k)}
    return [{**results[name], "hits": (
        distinct_evidence(results[name]["hits"], top_k)
        if deduplicate_baselines and name in {"bm25", "dense"} else results[name]["hits"][:top_k]
    )} for name in strategies]
