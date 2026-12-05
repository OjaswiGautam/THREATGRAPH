# ADR-001: Evaluation Protocol, Splits, and Temporal Semantics

## Status
Draft (Phase 0 — System Architect)

## Decisions
1. **Dev vs. Test Split**: Introduce a dedicated red-team-active dev period for threshold and hyperparameter tuning. Test labels remain unread until Phase 5 final evaluation.
2. **Primary Metrics (Case-Level at Budget)**:
   - Red-team-covering cases per day (within top-50 budget)
   - Time to first detection (TTD)
   - Compromised user/host coverage
   - Label-aware suppression recall (eval-only)
3. **Timestamp Tie & Batch Semantics**: Events sharing the same integer `event_time_s` must never use each other's state updates during scoring (`strictly < event_time_s` for past-only features and memory updates).
