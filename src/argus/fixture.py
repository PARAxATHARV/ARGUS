"""Fictional, exact-key records and grading cases for the Phase 0 smoke test."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Evidence:
    evidence_id: str
    key: str
    quote: str


RECORDS = (
    Evidence("F001", "ALDER-17", "The ALDER-17 program lists supplier code CINDER-Q79."),
    Evidence("F002", "CINDER-Q79", "CINDER-Q79 ships synthetic graphite from Norway."),
    Evidence("F003", "BIRCH-24", "The BIRCH-24 program lists supplier code EMBER-K42."),
    Evidence("F004", "EMBER-K42", "EMBER-K42 ships battery-grade nickel from Finland."),
)


@dataclass(frozen=True)
class Case:
    question: str
    expected_ids: frozenset[str]
    bridge_key: str | None = None
    excluded_id: str | None = None
    requires_gap: bool = False


CASES = {
    "direct": Case(
        "Which country does EMBER-K42 ship from?", frozenset({"F004"})
    ),
    "dependent": Case(
        "What material does the ALDER-17 program's supplier ship, and from which country?",
        frozenset({"F001", "F002"}),
        bridge_key="CINDER-Q79",
    ),
    "dependent-alternate": Case(
        "Which material and shipment country are documented for the BIRCH-24 supplier?",
        frozenset({"F003", "F004"}),
        bridge_key="EMBER-K42",
    ),
    "bridge-removed": Case(
        "What material does the ALDER-17 program's supplier ship, and from which country?",
        frozenset(),
        excluded_id="F001",
        requires_gap=True,
    ),
}
