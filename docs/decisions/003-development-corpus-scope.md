# 003. Initial BMW development corpus scope

Use a 30-document English-language development corpus with publications dated from 2019 through 2025. This covers the 2019 Australian lithium agreement, the 2021 Livent agreement and subsequent Fenix audit reporting, and later changes in battery production, recycling and EU policy. The bounded date range allows development questions about what was knowable at a specified date.

- Start with lithium and cobalt because the project can pair BMW sourcing announcements with supplier, operator or audit evidence. Treat supplier ownership, facility location, contract announcements and completed deliveries as distinct claims.
- Include battery cell production and assembly, battery recycling, and selected lower-carbon steel and aluminium agreements. Operational updates can test whether a reported milestone supports an earlier plan. These additions also supply related terms and alternate suppliers that make retrieval harder.
- Include original and amending EU battery texts for historical date questions. Use the original critical raw materials and CBAM annexes for classification and commodity context. Questions about legal applicability require the relevant version, scope and effective date.
- Keep each relationship or event in one source family for dataset splitting. The graphite pilot and this corpus share the critical raw materials act, so group its manifestations together if the corpora are combined. Any later frozen evaluation needs distinct questions and human-reviewed references, with related examples grouped before splitting.
- Record the source URL, publication date, retrieval date, rights statement and selection in the manifest. GitHub stores those records and acquisition code. Original source bytes and extracted passages stay in `artifacts/`. Stable binary files use checksums. A new HTML byte version stays separately addressable through its snapshot and source hash.

The playbook calls for this small corpus before building the full investigation workflow. Expand toward 300–500 documents after the vertical slice exercises the retrieval, verification and reporting path on real sources.
