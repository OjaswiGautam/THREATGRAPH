# TreatGraph v1 — Phase-Wise Execution Plan (16-Week Reference)

Team Roles: **System Architect**, **Backend Engineer**, **Frontend Engineer**, **ML Engineer**, **QA Engineer**.

## Phase 0 — Data Truth & Evaluation Harness (Weeks 1–2)
- **System Architect**: Author evaluation protocol (dev/test split, case-level metrics), timestamp tie/batch semantics, and ADRs. Freeze only event, score, and alert Parquet contracts.
- **Backend Engineer**: Build M1/M2 for auth-only LANL ingestion, manifests, quarantine, and red-team label join with match-rate reporting.
- **ML Engineer**: Implement trivial heuristics (first-seen, frequency) and measure daily remote-auth alert volume.
- **QA Engineer**: Build label-isolation mount test, determinism test, and shuffled-future leakage canary.
- **Frontend Engineer**: UX wireframes and Cytoscape.js spike on `contracts/fixtures/case_detail.example.json`.
- **Gate**: Label match rate documented; baseline metrics reproducible.

## Phase 1 — End-to-End Offline Baseline (Weeks 3–5)
- **System Architect**: Finalize non-saturated scoring, quantile priority, reordered correlate (`M7 -> M6/budget -> M8 -> M10`), and stable `case_key`.
- **ML Engineer**: Rolling-baseline `rarity` detector tuned strictly on the dev period. *(Rolling-baseline rarity detector implementation complete and supervisor-approved for freeze. Real-LANL development-period hyperparameter tuning remains pending dataset availability; see [phase1_ml_freeze.md](phase1_ml_freeze.md).)*
- **Backend Engineer**: M7 correlation with hub-drop logging, daily budget (50/day), and stable `case_key`.
- **QA Engineer**: Case-level metric tests, percolation & giant-component checks.
- **Frontend Engineer**: Static read-only case viewer reading exported JSON files.
- **Gate**: Case-level metrics at budget reported against trivial baselines.

## Phase 2 — Learned Detectors (Weeks 6–9)
- **ML Engineer**: `iforest` and `static_linkpred` (>= 5 seeds each).
- **System Architect**: Define graph window size and edge-decay parameters.
- **Backend Engineer**: M3/M4 past-only graph and feature builders.
- **QA Engineer**: Leakage canaries on features and seed-variance reports.
- **Frontend Engineer**: Detector comparison views from evaluation exports.
- **Gate**: A learned model beats `rarity` at case level, or is dropped.

## Phase 3 — Serving MVP (Weeks 10–12)
- **System Architect**: Freeze `contracts/openapi.yaml` from real Alert/Reason/Case objects.
- **Backend Engineer**: PostgreSQL schema + Alembic migrations, atomic M10 publish, read APIs, verdicts, simple auth.
- **Frontend Engineer**: Queue, case detail (graph + evidence timeline), and verdict form.
- **QA Engineer**: Schemathesis contract tests, publish-failure rollback test, end-to-end trace test.
- **ML Engineer**: Export pipeline outputs and verify DB-vs-eval metric parity.
- **Gate**: End-to-end trace works; failed publish keeps previous run visible.

## Phase 4 — Explanation & Robustness (Weeks 13–14)
- **ML Engineer**: Tactic-level reasons, `faithfulness_delta` definition/test, optional `temporal_gnn` (only if it beats Phase 2 over >= 5 seeds).
- **System Architect**: Adversarial threat review (mimicry, hub pivoting, slow-and-low, budget flood, feedback poisoning).
- **QA Engineer**: Execute adversarial suite (`tests/adversarial/`).
- **Backend Engineer**: Run M8 explain on budget survivors only; audit-log completeness.
- **Frontend Engineer**: Coverage warnings and evidence UX.
- **Gate**: Documented degradation under each adversarial scenario.

## Phase 5 — Reproducibility & Final Report (Weeks 15–16)
- **System Architect**: Claims & limitations write-up (single dataset, portability deferred).
- **ML Engineer**: Single frozen test-period run.
- **Backend Engineer**: Clean-checkout rebuild and reproduction run.
- **QA Engineer**: Full regression suite and sign-off.
- **Frontend Engineer**: Analyst walkthrough study (if available).
- **Gate**: Independent clean-environment reproduction of headline metrics.
