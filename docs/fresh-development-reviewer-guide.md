# Fresh development bank — independent reviewer guide

Snapshot 41, graph generation 6. This is a **development-only** review, not private examiner evaluation.

AI-assisted screening is recorded in `results/phase1/fresh-development-review-screening.json`. It is not a human approval.

## Review materials (local only)
Open `artifacts/evaluation/fresh-review-01`. Inspect:
- `review-packet.json`: the question, cutoff, reference claims, alternatives and compact diagnostic packet for each case.
- The two `gap-*.json` files: all eligible canonical extracted text for the respective cutoff.
- `decisions.json`: blank decision template bound to these exact artifacts.

Do not modify the source packet or gap exports. A reviewer should be a real person independent of the question author, and ideally independent of implementation decisions. Read the underlying evidence, not just the AI screening summary. Verify scope, dates, roles, units, alternative evidence, and that each positive atom is supported; confirm compact packets contain sufficient context. Review missing-evidence cases against the entire eligible extracted corpus, including equivalent names and units.

## Case-specific checks
| Case | Check |
|---|---|
| fresh-jetti-exact | Investment target; not a supply contract. |
| fresh-jetti-chain | Identify investor/technology company/mine attribution from the requested dated announcements; no inference of shipment or independent legal ownership. |
| fresh-capstone-metric | Per-irrigated-area cathode output; distinguish total production and forecasts. |
| fresh-jetti-absent | Distinguish mine output, capacity, planned recovery, stockpile tonnes, and customer delivery. Check all 21 eligible documents / 26 spans. |
| fresh-rubber-certification | Both certified feedstocks and certification organisation. Equivalent BMW and Pirelli evidence; same launch family. |
| fresh-rubber-facility | Planned production in Rome, Georgia, not a claim about later actual production. |
| fresh-rubber-project | Local coordinating consortium and location; do not confuse consortium with international sponsor. |
| fresh-rubber-partial | Target vs measured conserved area; check all 14 eligible documents / 19 spans. No zero-area inference. |
| fresh-eudr-temporal | Operative 2024 replacement provision and cutoff, not recital or original date. |
| fresh-eudr-revision | Original and 2025 replacement dates; distinguish revision from simultaneous conflict. No current consolidated-law conclusion. |

## Record actual decisions
The reviewer fills their own name/identifier in the top-level `reviewer` field of `decisions.json`. For each case, enter `decision: approved` only if actually satisfied, and write a specific `review_note` explaining the judgment. For both gap cases also write `gap_review_note` describing the sources and reasoning checked. Retain all hashes and IDs. Do not copy AI notes as if human work had occurred. If any case is unsuitable, leave it pending and communicate corrections; revise pending bank and regenerate review packet in a new directory.

After genuine approval of every case:
```bash
uv run --offline --frozen --no-sync python -m argus.development_review finalize \
  --snapshot 41 \
  --bank artifacts/evaluation/fresh-development-ai-reviewed-pending.jsonl \
  --directory artifacts/evaluation/fresh-review-01 \
  --output artifacts/evaluation/fresh-development-reviewed.jsonl
```

This checks metadata and canonical evidence; it cannot authenticate human independence or automatically certify semantics. Keep the approved bank local. Freeze and run the paired development experiment only after finalization. Do not change the Git commit between freeze and completed evaluation; keep private final gold separate.
