# ADR-002: Scoring, Priority, Correlate Order, and Stable Case Key

## Status
Draft (Phase 1 — System Architect)

## Decisions
1. **Correlate Execution Order**: `M7 (link alerts) -> M6 (rank & daily 50-case budget) -> M8 (explain survivors only) -> M10 (atomic publish)`.
2. **Risk & Priority**: Aggregate raw detector z-scores/ranks instead of saturated >=0.999 percentiles. Omit criticality term on LANL (or snapshot mutable criticality into `config_hash`). Assign priority 1–4 by quantiles of published cases.
3. **Stable `case_key`**: Compute SHA-256 over `(earliest_alert_event_id, sorted(entity_ids))` rather than the exact alert list, preserving analyst verdict continuity across minor threshold reruns.
