import asyncio
from types import SimpleNamespace

from argus.graph_diagnostics import replay_window
from argus.relation_diagnostics import inspect_proposal
from argus.relation_extraction import Relation, ground_relation


def proposal(subject, predicate, object_):
    return Relation(subject=subject, predicate=predicate, object=object_, time_text="")


def test_diagnostics_preserve_grounding_and_explain_rejections():
    window = {"excerpt": "Graphite Works owns Valley Mine.", "start_char": 7,
              "evidence_id": "fictional", "document_id": "fixture",
              "chunk_id": "chunk", "anchor": "section:1"}
    valid = proposal("Graphite Works", "owns", "Valley Mine")
    assert inspect_proposal(window, valid, {})["assertion"] == ground_relation(window, valid, {})
    missing = proposal("Unknown Company", "owns", "Valley Mine")
    assert inspect_proposal(window, missing, {})["reason"] == "participant_not_copied_from_window"
    wrong = proposal("Graphite Works", "located_in", "Valley Mine")
    assert inspect_proposal(window, wrong, {})["reason"] == "no_matching_bounded_span_or_relation_cue"
    aliases = {"graphite works": {"Graphite A", "Graphite B"}}
    assert inspect_proposal(window, valid, aliases)["reason"] == "ambiguous_alias"

    class Model:
        async def ainvoke(self, messages):
            assert "Graphite Works" in messages[1][1]
            return SimpleNamespace(content='{"relations":[]}')

    cached = {"mentions": [{"text": "Graphite Works", "label": "ORG"}],
              "proposed": 1, "rejected": 1}
    replay = asyncio.run(replay_window(window, cached, Model(), {}))
    assert replay["original_rejected_count"] == 1
    assert replay["original_proposals_available"] is False
    assert replay["replayed_proposals"] == []


def test_cache_only_audit_distinguishes_empty_proposals_and_missing_cache():
    from argus.graph_cache_audit import summarize_cached

    base = {"document_id": "fixture", "evidence_id": "E", "anchor": "section:1",
            "start_char": 0, "excerpt": "Example"}
    windows = [{**base, "chunk_id": k} for k in ("empty", "rejected", "missing")]
    cache = {
        "empty": {"proposed": 0, "rejected": 0, "edges": [], "mentions": [],
                  "proposal_diagnostics": []},
        "rejected": {"proposed": 1, "rejected": 1, "edges": [], "mentions": [{}],
                     "proposal_diagnostics": [{"reason": "no_matching_bounded_span_or_relation_cue"}]},
    }
    result = summarize_cached(windows, cache.get)
    row = result["documents"]["fixture"]
    assert row["windows"] == 3 and row["cached"] == 2
    assert row["zero_proposal_windows"] == 1
    assert row["proposed"] == row["rejected"] == 1
    assert row["accepted_proposals"] == 0
    assert row["reason_counts"]["no_matching_bounded_span_or_relation_cue"] == 1
    assert len(result["proposal_records"]) == 1
