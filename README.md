# TreatGraph v1

Batch-replay research prototype for enterprise lateral-movement detection, case correlation, and analyst-facing evidence triage on the LANL Multi-Source Cyber-Security Events dataset.

## Architecture Overview
TreatGraph is structured as a modular monolith (`backend/`) paired with a React/TypeScript web client (`web/`) and shared schemas (`contracts/`):
- **M0 (`contracts`)**: Shared types, enums, manifests, error envelopes, and config schemas.
- **M1–M2 (`ingest`, `entity`)**: Auth-first LANL parsing, quarantine handling, and entity resolution.
- **M3–M5 (`graph`, `features`, `detect`)**: Past-only time-windowed graph/feature builders and gated detectors (`rarity` -> `iforest` -> `static_linkpred` -> gated `temporal_gnn`).
- **M7 -> M6 -> M8 -> M10 (`correlate`, `rank`, `explain`, `publish`)**: Case linking with hub logging, daily alert budgeting (top 50/day), explanation on budget survivors only, and atomic PostgreSQL publish.
- **M9 (`eval`)**: Isolated evaluation module (only module with access to `data/labels/`) reporting **case-level metrics at budget** alongside secondary event-level metrics.
- **M11–M13 (`api`, `web`, `worker`)**: FastAPI service, Cytoscape-based SOC UI, and PostgreSQL `SKIP LOCKED` pipeline worker (deferred to Phase 3 until detectors prove case-level signal).

## Phased Execution Plan
See `docs/phase_plan.md` for full role-mapped deliverables across **Backend, Frontend, ML, QA, and System Architect**:
- **Phase 0**: Data truth, Parquet contracts, label-join match rate, and leakage canaries.
- **Phase 1**: Offline `rarity` baseline with rolling calibration, correlation, budget, and case-level eval.
- **Phase 2**: Learned detectors (`iforest`, `static_linkpred`) over >= 5 seeds with strict past-only features.
- **Phase 3**: OpenAPI freeze from real objects, PostgreSQL serving MVP, atomic publish, and SOC UI.
- **Phase 4**: Tactic-level explanations on budget survivors, `faithfulness_delta`, and adversarial robustness suite.
- **Phase 5**: Single frozen test-period run, clean-checkout reproduction, and final limitations report.

## Quickstart (Phase 0 Offline CLI)
```bash
cd backend
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest
lint-imports
```
