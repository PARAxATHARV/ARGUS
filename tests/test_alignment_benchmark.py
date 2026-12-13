from argus.alignment_benchmark import fixture_score, summarize, load_fixtures


def test_fixture_semantic_score_separates_validity_and_correctness():
    expected = {"fictional:a": {"period": "different", "entity": "same"},
                "fictional:b": {"period": "same"}}
    records = [
        {"pair_id": "fictional:a", "origin": "fictional_injected_signal",
         "status": "invalid_alignment_quotes", "invalid_axes": ["entity"],
         "alignment": {"period": {"relation": "different"}, "entity": {"relation": "same"}}},
        {"pair_id": "fictional:b", "origin": "fictional_injected_signal",
         "status": "aligned_conflict_candidate", "invalid_axes": [],
         "alignment": {"period": {"relation": "different"}}},
    ]
    score = fixture_score(records, expected)
    assert score["scored_axes"] == 3
    assert score["raw_correct"] == 2
    assert score["integrity_correct"] == 1
    summary = summarize(records, [], expected)
    assert summary["fictional"]["schema_and_quote_valid"] == 1
    assert summary["real_semantic_accuracy"] is None


def test_fixture_inputs_do_not_include_expected_labels():
    from pathlib import Path

    pairs, expected, fingerprint = load_fixtures(Path("data/alignment-development-fixtures.json"))
    assert len(pairs) == len(expected) == 12
    assert all("expected_axes" not in p for p in pairs)
    assert all(p["origin"] == "fictional_injected_signal" for p in pairs)
    assert len(fingerprint) == 64
