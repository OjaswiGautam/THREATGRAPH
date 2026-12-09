# ADR-001: Evaluation Protocol, Splits, and Temporal Semantics

## Status
Accepted Remediated Baseline (Phase 0–1 — System Architect & ML Engineering)

## Decisions
1. **Dev vs. Test Split**: Introduce a dedicated red-team-active dev period for threshold and hyperparameter tuning. Test labels remain unread until Phase 5 final evaluation.
2. **Primary Metrics (Case-Level at Budget)**:
   - Red-team-covering cases per day (within top-50 budget)
   - Time to first detection (TTD)
   - Compromised user/host coverage
   - Label-aware suppression recall (eval-only)
3. **Timestamp Tie & Batch Semantics**: Events sharing the same integer `event_time_s` must never use each other's state updates during scoring (`strictly < event_time_s` for past-only features and memory updates).
4. **Authoritative Remediated Temporal Split (Supersedes Legacy PDF Split)**:
   - **Training**: `event_time_s < 604800` (Days 0–6)
   - **Development / Calibration**: `604800 <= event_time_s < 1209600` (Days 7–13)
   - **Held-out Test**: `event_time_s >= 1209600` (Day 14+, under strict embargo until Phase 5)
   - **Supersession Note**: `docs/TreatGraph System Architecture Specification.pdf` (pp. 20–21) retains legacy 33h / 41h (`147,600 s`) split boundaries from prior to the Architecture Review Remediation (`docs/review_remediation_checklist.md` C3, C4). Those PDF split numbers are superseded by `configs/base.yaml` and this ADR; the original PDF is left unmodified as a historical artifact.
5. **Phase 1 Lag-Aware Novelty Semantics (`RollingRarityDetector`)**:
   - **Rolling window & frequency counts**: Active observations lie strictly within `[t - lag_seconds - window_seconds, t - lag_seconds)` (lower boundary inclusive, upper boundary exclusive).
   - **Lag-aware global first-seen**: `global_src_seen` and `global_user_seen` consider only lag-eligible historical observations with timestamps strictly less than `t - lag_seconds`. Observations enter global history only when promoted across the strict lag boundary, never while inside `[t - lag_seconds, t)`.
   - **Expiration**: Window expiration removes observations from rolling counts while preserving previously lag-eligible pairs in global history.
   - **Zero-lag & ties**: Zero-lag configurations (`min_lag_hours: 0`) remain strictly `< t` causal; same-timestamp observations remain isolated.
   - **Phase 0 preservation**: Frozen Phase 0 `RarityDetector` (`configs/detectors/rarity.yaml`) behavior remains unchanged.
