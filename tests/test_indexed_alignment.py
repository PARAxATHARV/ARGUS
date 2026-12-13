import asyncio
import json
from types import SimpleNamespace

from argus.alignment import AXES
from argus.indexed_alignment import IndexedAlignment, assess_indexed_pairs, resolve_selection, segments


def selection(**overrides):
    fields = {a: {"relation": "not_applicable", "claim_id": "", "evidence_id": ""} for a in AXES}
    for a in ("entity", "proposition"):
        fields[a] = {"relation": "same", "claim_id": "C1", "evidence_id": "S1"}
    fields.update(overrides)
    return IndexedAlignment.model_validate(fields)


def test_segments_are_exact_and_cover_non_whitespace():
    text = "  First sentence. Second; Third sentence.\nPublication: 2026-01-01\n" + "word " * 200
    parts = segments(text, "S", 60)
    assert all(p["text"] == text[p["start"]:p["end"]] and len(p["text"]) <= 60 for p in parts)
    covered = {i for p in parts for i in range(p["start"], p["end"])}
    assert all(i in covered for i, char in enumerate(text) if not char.isspace())
    assert len({p["id"] for p in parts}) == len(parts)


def test_resolution_rejects_wrong_side_missing_and_unknown_ids():
    c = segments("Mine A produced graphite.", "C", 500)
    e = segments("Mine A produced graphite.", "S", 600)
    resolved, invalid = resolve_selection(selection(), c, e)
    assert not invalid
    assert resolved.entity.claim_quote == c[0]["text"]
    assert resolved.entity.evidence_quote == e[0]["text"]
    bad = selection(entity={"relation": "same", "claim_id": "S1", "evidence_id": "S9"},
                    period={"relation": "unknown", "claim_id": "C1", "evidence_id": ""},
                    proposition={"relation": "different", "claim_id": "C1", "evidence_id": ""})
    assert resolve_selection(bad, c, e)[1] == ["entity", "proposition", "period"]


def test_indexed_alignment_preserves_fail_closed_routing():
    class Model:
        def __init__(self, value):
            self.value = value

        async def ainvoke(self, messages):
            data = json.loads(messages[1][1])
            assert data["claim_segments"][0]["id"] == "C1"
            return SimpleNamespace(content=self.value.model_dump_json())

    pair = {"claim": "Mine A produced graphite.", "premise": "Mine A produced graphite.",
            "passage_only": "neutral", "contextual": "entailment"}
    record = asyncio.run(assess_indexed_pairs([pair], Model(selection())))[0]
    assert record["status"] == "aligned_support_candidate"
    assert record["publication_status"] == "withheld_pending_verified_gate"
    invalid = selection(entity={"relation": "same", "claim_id": "C999", "evidence_id": "S1"})
    record = asyncio.run(assess_indexed_pairs([pair], Model(invalid)))[0]
    assert record["status"] == "invalid_segment_selection"
    assert record["publication_status"] == "withheld_pending_verified_gate"
