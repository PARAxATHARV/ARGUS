"""Diagnostic explanations for the existing relation grounding gate."""
from argus.relation_extraction import ground_relation, source_match, supporting_span
from argus.relationships import entity_key


def inspect_proposal(window, candidate, aliases):
    """Explain the existing gate without altering its acceptance criteria."""
    edge = ground_relation(window, candidate, aliases)
    text = window["excerpt"]
    if edge is not None:
        reason = "accepted"
    elif source_match(text, candidate.subject) is None or source_match(text, candidate.object) is None:
        reason = "participant_not_copied_from_window"
    else:
        span = supporting_span(text, candidate)
        if span is None:
            reason = "no_matching_bounded_span_or_relation_cue"
        else:
            _, _, subject, object_ = span
            a = aliases.get(entity_key(subject[0]), {subject[0]})
            b = aliases.get(entity_key(object_[0]), {object_[0]})
            reason = "ambiguous_alias" if len(a) != 1 or len(b) != 1 else "same_canonical_entity"
    return {"proposal": candidate.model_dump(), "reason": reason, "assertion": edge}
