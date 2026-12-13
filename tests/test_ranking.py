import math

from argus.ranking import distinct_evidence, reciprocal_rank_fusion, rerank_passages
from argus.retrieval_eval import DevelopmentCheck, evidence_group_ranks


def test_fusion_preserves_rank_provenance_and_reranks_before_span_deduplication():
    opening = {"chunk_id": "a", "evidence_id": "amendment", "text": "Background on the schedule."}
    operative = {"chunk_id": "b", "evidence_id": "amendment", "text": "The amended date is 18 August 2027."}
    market = {"chunk_id": "c", "evidence_id": "market", "text": "Market context."}
    fused = reciprocal_rank_fusion({"bm25": [opening, operative], "dense": [market, opening]})
    assert [hit["chunk_id"] for hit in fused] == ["a", "c", "b"]
    assert fused[0]["retriever_ranks"] == {"bm25": 1, "dense": 2}
    assert math.isclose(fused[0]["rrf_score"], 1 / 61 + 1 / 62)
    assert "rrf_score" not in opening

    class Judge:
        def scores(self, query, passages):
            assert query == "When does the amendment apply?"
            assert ["Background" in passage for passage in passages] == [True, False, False]
            return [-1.0, None, 2.0]

    reranked = rerank_passages("When does the amendment apply?", fused, Judge())
    assert [hit["chunk_id"] for hit in reranked] == ["b", "a", "c"]
    distinct = distinct_evidence(reranked, 3)
    assert [hit["chunk_id"] for hit in distinct] == ["b", "c"]
    assert distinct[0]["retriever_ranks"] == {"bm25": 2}


def test_evidence_check_requires_answer_text_in_the_same_passage():
    check = DevelopmentCheck(case_id="date", question="When does the amendment apply?", required=[[
        {"document": "law", "terms": ["Article 48", "18 August 2027"]},
    ]])
    hits = [
        {"document_id": "law", "text": "Article 48 describes the original requirements.", "rank": 1},
        {"document_id": "law", "text": "This amendment takes effect on 18 August 2027.", "rank": 2},
        {"document_id": "law", "text": "Article 48 now uses 18\u00a0August 2027.", "rank": 3},
    ]
    assert evidence_group_ranks(check, hits[:2]) == [None]
    assert evidence_group_ranks(check, hits) == [3]
