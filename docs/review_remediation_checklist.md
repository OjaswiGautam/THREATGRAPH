# Architecture Review Remediation Checklist

Tracks all Critical and High items from the Independent Architecture Review:

- [ ] **C1 (Case-level evaluation)**: M9 reads candidate/published cases & budget output; reports red-team-covering cases/day at budget, time-to-first-detection, compromised entity coverage, and label-aware suppression recall.
- [ ] **C2 (Non-saturated scoring & priority)**: Replace saturated percentile formula with raw z-score/rank aggregation; drop dead criticality term on LANL; define priority via quantiles of published cases; log hub-excluded links.
- [ ] **C3 (Baseline & calibration horizon)**: Use expanding/rolling baseline with >= 7-day rolling calibration (or fixed 24–72h lag) instead of 33h fit / 8h calibration.
- [ ] **C4 (Sanctioned dev/test split)**: Add a red-team-active dev split for tuning; keep test split untouched until Phase 5.
- [ ] **H1 (Defer serving layer)**: Keep Phases 0–2 CLI + Parquet; freeze `openapi.yaml` in Phase 3 after real objects exist.
- [ ] **H2 (Temporal & tie semantics)**: Define same-second tie handling and batch semantics; enforce via `tests/leakage/test_future_shuffle_canary.py`.
- [ ] **H3 (Reorder correlate & constrain explanations)**: Run `M7 -> M6/budget -> M8 (survivors only) -> M10`; tactic-level ATT&CK tags only; define or drop `faithfulness_delta`.
- [ ] **H4 (Stable case_key)**: Hash earliest alert + sorted entity set instead of exact alert set.
- [ ] **H5 (Adversarial suite)**: Add mimicry, slow-and-low, noise-flood, and weekend drift tests in `tests/adversarial/`.
