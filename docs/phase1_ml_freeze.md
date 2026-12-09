# TreatGraph — Phase 1 ML Engineering Implementation Freeze

## 1. Official Status

| Workstream / Gate | Status | Notes |
| --- | --- | --- |
| Phase 0 (`RarityDetector`, contracts, M1/M2/M9) | **FROZEN** | Unchanged against baseline commit `e195d25` |
| Phase 1 ML implementation (`RollingRarityDetector`) | **APPROVED FOR FREEZE** | Implementation verified and supervisor-approved |
| Phase 1 synthetic development validation | **COMPLETE** | Deterministic synthetic dev tuning & leakage suite verified |
| Phase 1 real-LANL development tuning | **PENDING** | Blocked on authorized LANL dataset availability |
| Phase 1 final hyperparameter freeze | **PENDING** | Provisional defaults preserved until real-LANL dev tuning |
| Phase 1 empirical milestone acceptance | **CONDITIONAL** | Awaits real-LANL dev tuning and downstream M7/M6/M9 case eval |

**Official Phase 1 ML Engineering Objective**:
> "Rolling-baseline rarity detector tuned strictly on the dev period."

This document records the formal implementation freeze checkpoint. No further detector feature development is included.

---

## 2. Frozen Technical Specification

### 2.1 Implemented Rolling Detector
- Module: `backend/src/treatgraph/detect/rarity_rolling.py` (`RollingRarityDetector`, `RollingRarityConfig`, `_RollingState`, `RollingWindowSnapshot`, `RollingRarityArtifact`).
- CLI integration: `backend/scripts/run_stage.py rarity-baseline --detector-mode rolling` (backed by `backend/src/treatgraph/detect/baseline_io.py`).
- Eligibility contract (`backend/src/treatgraph/detect/base.py`): scores remote authentication events (`source == "auth"`, non-empty `src_host_id` and `dst_host_id`, `src_host_id != dst_host_id`), allowing both `Success` and `Fail` events.

### 2.2 Approved Temporal, Lag, and Novelty Semantics
As codified in `docs/adrs/ADR-001-evaluation-and-splits.md` (Decisions 4–5):
- **Rolling window boundaries**: Active window and frequency counts (`src_counts`, `user_counts`, `window_queue`) cover strictly `[t - lag_seconds - window_seconds, t - lag_seconds)`.
  - Lower boundary `t - lag_seconds - window_seconds` is **inclusive**.
  - Upper boundary `t - lag_seconds` is **exclusive**.
- **Lag-aware global first-seen**: `global_src_seen` and `global_user_seen` consider only lag-eligible historical observations with timestamps strictly less than `t - lag_seconds`.
  - When `lag_seconds > 0`, `record_group()` buffers observations in `lag_queue`; `advance_to()` adds pairs to `global_src_seen` and `global_user_seen` only upon crossing the strict lag boundary (`tau < t - lag_seconds`).
  - Rolling-window expiration removes observations from `window_queue`, `src_counts`, and `user_counts` while preserving previously lag-eligible pairs in global history.
  - When `min_lag_hours == 0`, `record_group()` updates rolling counts and global history strictly after scoring timestamp `t` (`< t` causal).
- **Same-timestamp isolation**: `_group_by_timestamp()` groups events by `(event_time_s, event_id)` and scores every event in a timestamp group before calling `record_group()`.
- **Calibration immutability & transitions**: `fit()` snapshots `(window_entries, lag_entries, global_src_seen, global_user_seen)`. `calibrate()` freezes `FrozenCalibrationStats(mean, std, sorted_raw_scores)` from development-window events prior to test scoring. `score()` creates a local working `_RollingState` and never mutates `artifact.snapshot` or `artifact.calibration`.

### 2.3 Authoritative Temporal Splits & Supersession Notice
Authoritative splits (`configs/base.yaml` and `docs/adrs/ADR-001-evaluation-and-splits.md`):
- **Training**: `event_time_s < 604800` (Days 0–6)
- **Development / Calibration**: `604800 <= event_time_s < 1209600` (Days 7–13)
- **Held-out Test**: `event_time_s >= 1209600` (Day 14+, strictly embargoed until Phase 5)

**Supersession Note**: `docs/TreatGraph System Architecture Specification.pdf` (pp. 20–21) retains legacy 33h / 41h (`147,600 s`) split numbers from prior to the Architecture Review Remediation (`docs/review_remediation_checklist.md` C3, C4). Those PDF numbers are superseded by `configs/base.yaml` and `ADR-001`; the original PDF is retained unmodified as a historical artifact.

### 2.4 Phase 0, Schema, and Manifest Compatibility
- Frozen Phase 0 detector (`backend/src/treatgraph/detect/rarity.py` and `configs/detectors/rarity.yaml`) is completely untouched.
- Output Parquet schema strictly conforms to `contracts/parquet_schemas/scores.schema.json` (`schema_version: "1.0.0"`).
- Stage outputs are atomically staged and published with `StageManifest` SHA-256 integrity metadata (`backend/src/treatgraph/contracts/atomic.py`).

---

## 3. Validation Evidence Recorded at Freeze

Executed in `backend/` using `backend/.venv`:
- `pytest -v`: **46 passed in 1.86s** (exit code `0`), including **11 leakage tests** in `backend/tests/leakage/` (9 rolling-rarity leakage/boundary tests in `test_rolling_rarity_leakage.py` + `test_future_shuffle_canary.py` + `test_label_isolation.py`).
- `lint-imports`: **Analyzed 44 files, 33 dependencies; Contracts: 3 kept, 0 broken** (exit code `0`).
- `ruff check src tests`: **All checks passed!** (exit code `0`).
- `ruff check scripts/run_phase1_dev_experiment.py`: **All checks passed!** (exit code `0`).
- **Synthetic reproducibility**: Two independent invocations of `run_phase1_dev_experiment.py --mode synthetic` produced identical JSON outputs (excluding wall-clock `runtime_seconds`).
- **Dev-eval leakage guards**: Verified `run_phase1_dev_experiment.py --mode dev-eval` rejects any input dataset or label file containing `event_time_s >= 1209600` with `LEAKAGE_CHECK` (non-zero exit), and exits `0` on valid `< 1209600` dev inputs.

---

## 4. Synthetic Experiment Summary & Provisional Configuration

### 4.1 Reproducible Entry Point & Artifact
- Script: `backend/scripts/run_phase1_dev_experiment.py` (`--mode synthetic` and `--mode dev-eval`).
- Synthetic artifact: `data/eval/phase1_synthetic_dev/experiment_results.json` (`is_synthetic: true`, `is_retrospective_dev_tuning: true`, seed `42`, 1,297 train events, 1,297 dev events, 21 dev positives).

### 4.2 Synthetic Results (Event-Level Only, Retrospective Dev Normalization)
| Candidate | `ROC-AUC` | `AP` | `percentile >= 0.95` (P / R / F1 / Alerts) | `percentile >= 0.999` (P / R / F1 / Alerts) | `z_score >= 3.5` (P / R / F1 / Alerts) |
| --- | ---: | ---: | --- | --- | --- |
| Phase 0 reference (`rarity`) | 1.000000 | 1.000000 | 0.3231 / 1.0000 / 0.4884 / 65 | 1.0000 / 0.2857 / 0.4444 / 6 | 1.0000 / 0.2857 / 0.4444 / 6 |
| Provisional YAML (`window_days=7, lag=24, window, w=0.6`) | 0.998041 | 0.807692 | 0.2877 / 1.0000 / 0.4468 / 73 | 0.8077 / 1.0000 / 0.8936 / 26 | 0.8077 / 1.0000 / 0.8936 / 26 |
| Selected policy-eligible (`window_days=7, lag=24, global, w=0.6`) | 0.999720 | 0.972527 | 0.2877 / 1.0000 / 0.4468 / 73 | 1.0000 / 0.8571 / 0.9231 / 18 | 1.0000 / 0.8571 / 0.9231 / 18 |

**Limitations & Caveats**:
- Metrics are **event-level** only (not correlated cases or 50-case/day budget compliance) and **retrospective** with respect to calibration quantile/z-score normalization across `calib_events`.
- At `percentile >= 0.999`, `bisect_right` tie handling assigns `percentile = 1.0` to all 26 events tied at `raw_score = 1.0` (`21` positives + `5` dormant benign events) under the provisional `window` configuration.
- Synthetic attack bursts (`< 20 min`) and low synthetic benign pair cardinality favour rolling lag novelty; synthetic results cannot substitute for real-LANL tuning.

### 4.3 Provisional Configuration (Preserved Unchanged)
`configs/detectors/rarity_rolling.yaml` retains its provisional configuration (NOT overwritten by synthetic grid search):
```yaml
detector: rarity_rolling
baseline_mode: rolling_window
window_days: 7
min_lag_hours: 24
first_seen_mode: window
first_seen_weight: 0.6
freq_smoothing: 1.0
```
- **Policy constraints**: `window_days >= 7` and `24 <= min_lag_hours <= 72` (`review_remediation_checklist.md` C3 & `configs/base.yaml`).
- **Tunable hyperparameters**: `window_days` (`>= 7`), `min_lag_hours` (`24..72`), `first_seen_mode` (`window` / `global`), `first_seen_weight` (`0.0..1.0`), `freq_smoothing` (`>= 1.0`).

---

## 5. Frozen Implementation Boundary & Checkpoint Evidence

### 5.1 Boundary Classification
1. **Frozen Implementation**:
   - `backend/src/treatgraph/detect/rarity_rolling.py`
   - `backend/src/treatgraph/detect/base.py`
   - `backend/src/treatgraph/detect/baseline_io.py`
   - `backend/src/treatgraph/detect/rarity.py` (Phase 0 frozen)
   - `backend/scripts/run_stage.py`
   - `backend/scripts/run_phase1_dev_experiment.py`
   - `configs/base.yaml`, `configs/detectors/rarity.yaml`
   - `contracts/parquet_schemas/scores.schema.json`, `contracts/parquet_schemas/events.schema.json`
   - `backend/tests/leakage/test_rolling_rarity_leakage.py`, `backend/tests/leakage/test_future_shuffle_canary.py`, `backend/tests/leakage/test_label_isolation.py`, `backend/tests/unit/test_rarity_rolling.py`, `backend/tests/unit/test_rarity_baseline.py`
   - `docs/adrs/ADR-001-evaluation-and-splits.md`, `docs/phase1_ml_freeze.md`
2. **Provisional Hyperparameters (Pending Real-Data Tuning)**:
   - `configs/detectors/rarity_rolling.yaml`
3. **Future Empirical Evaluation Artifacts (Not Yet Generated / Pending LANL)**:
   - `data/eval/lanl_dev_tuning/experiment_results.json`
   - Real-LANL dev/test score Parquet outputs and final post-tuning hyperparameter freeze commit.

### 5.2 Git & SHA-256 Checkpoint
- **Branch**: `main` (`origin/main`)
- **Base Commit**: `e195d25` (`chore: initial TreatGraph scaffold and Phase 0 baseline`)
- **Phase 0 Baseline Integrity**: `git diff --exit-code -- backend/src/treatgraph/detect/rarity.py configs/detectors/rarity.yaml "docs/TreatGraph System Architecture Specification.pdf"` exited `0` (unchanged).
- **Previous Git 128 Resolution**: The earlier `git diff` exit code `128` occurred because the shell working directory was `backend/` while a repository-root path (`backend/src/...`) was passed; running from repository root resolves cleanly with exit `0`.

| File | SHA-256 |
| --- | --- |
| `backend/src/treatgraph/detect/rarity.py` | `12ae882fd30a73d48de9004793e0eec9c7d57e067ddd18a72cca4584677d21f5` |
| `backend/src/treatgraph/detect/rarity_rolling.py` | `c03a5d9c9ede94118e8d35623ba4c53003ebcd939431f0f9c5f04473c4d2f476` |
| `backend/src/treatgraph/detect/base.py` | `11cbdb9ef2870d61ce71ac88a54b5271bb994e0d4105cfea7b773d9b6b00092a` |
| `backend/src/treatgraph/detect/baseline_io.py` | `f01f04f6e21a6b092d63e0fd561f3f686f451bdc8cf9a5f6450e0db606d88d1a` |
| `backend/scripts/run_stage.py` | `655dec74aa9803c709f9e61180092061327ab0ef65059ca14160de4a5baaf2a9` |
| `backend/scripts/run_phase1_dev_experiment.py` | `bd696f0660fce06204c862d45252aee6ad4a68b4e2c38831cecee442fd2ad294` |
| `configs/base.yaml` | `0a9569a04e135c6edbc139e737e663dba77954705f87936e28806ac2f6c94d6a` |
| `configs/detectors/rarity.yaml` | `04b38bde6d5ec934632b8f9bd7c7f841f95a2c1bb90dd966540fcaeb5c09001d` |
| `configs/detectors/rarity_rolling.yaml` | `79e677e45f027e79822277cd0a99ad47bd61ce03e0e7d6e42242691d566b74e8` |
| `contracts/parquet_schemas/scores.schema.json` | `1640e5f429708b63ba3ee86f83f4e40e47423b133a4323acd260fcb7a5dffe47` |
| `backend/tests/leakage/test_rolling_rarity_leakage.py` | `5875f79f502a42d4d16e6cfbb1d5b0719734168acf0b3ab42a2b6ca4836df647` |
| `backend/tests/unit/test_rarity_rolling.py` | `24ab3a3887c5c78529227fa17323fd1654b9c40854710e58a4d9a9d858753c8b` |
| `docs/adrs/ADR-001-evaluation-and-splits.md` | `79286cb93f34ad03c8548a3b6319d1c39276be222b903cb11209b21551e33a27` |

---

## 6. Remaining Real-LANL Development Tuning Workflow

All commands below assume `cd backend` with `.venv` active (`source .venv/bin/activate`). **Do not access or tune on `event_time_s >= 1209600` (held-out test embargo until Phase 5).**

1. **Place authorized LANL files & prepare train+dev-only inputs (`event_time_s < 1209600`)**:
   - Place full files at `../data/raw/lanl_cyber1/auth.txt` and `../data/labels/lanl_cyber1/redteam.txt` (eval-only).
   - Filter strictly `< 1209600` into separate dev-only files from repository root:
     ```bash
     awk -F, '$1 < 1209600' data/raw/lanl_cyber1/auth.txt > data/raw/lanl_cyber1/auth_dev.txt
     awk -F, '$1 < 1209600' data/labels/lanl_cyber1/redteam.txt > data/labels/lanl_cyber1/redteam_dev.txt
     ```
2. **Ingest training + dev-only authentication events**:
   ```bash
   python scripts/run_stage.py ingest \
     --input ../data/raw/lanl_cyber1/auth_dev.txt \
     --output-dir ../data/events/lanl_dev \
     --quarantine-dir ../data/quarantine/lanl-dev-ingest \
     --run-id lanl-dev-ingest
   ```
   *(Optional label-join audit on dev-only labels: `python scripts/run_stage.py label-join --events-dir ../data/events/lanl_dev --labels ../data/labels/lanl_cyber1/redteam_dev.txt --run-id lanl-dev-labels`)*
3. **Run the guarded `dev-eval` policy-compliant candidate grid**:
   ```bash
   python scripts/run_phase1_dev_experiment.py \
     --mode dev-eval \
     --events-dir ../data/events/lanl_dev \
     --labels ../data/labels/lanl_cyber1/redteam_dev.txt \
     --output ../data/eval/lanl_dev_tuning/experiment_results.json
   ```
4. **Compare specific policy-compliant candidate configs (`window_days >= 7`, `24 <= min_lag_hours <= 72`)**:
   - Copy `../configs/detectors/rarity_rolling.yaml` to a candidate YAML (e.g., `../configs/detectors/rarity_rolling_cand.yaml`) and evaluate via both `dev-eval` and CLI volume reports:
     ```bash
     python scripts/run_phase1_dev_experiment.py \
       --mode dev-eval \
       --events-dir ../data/events/lanl_dev \
       --labels ../data/labels/lanl_cyber1/redteam_dev.txt \
       --rarity-config ../configs/detectors/rarity_rolling_cand.yaml \
       --output ../data/eval/lanl_dev_tuning/cand_results.json
     python scripts/run_stage.py rarity-baseline \
       --detector-mode rolling \
       --rarity-config ../configs/detectors/rarity_rolling_cand.yaml \
       --events-dir ../data/events/lanl_dev \
       --run-id lanl-dev-rolling-cand
     ```
5. **Submit real-data dev tuning evidence for supervisor review**:
   - Provide `data/eval/lanl_dev_tuning/experiment_results.json`, `data/scores/lanl-dev-rolling-cand/reports/daily_volume_report.{json,md}`, and exact candidate YAML configs.
6. **Freeze selected hyperparameters only after supervisor approval**:
   - Update `configs/detectors/rarity_rolling.yaml` with the supervisor-approved dev-tuned parameters and record the final empirical Phase 1 hyperparameter freeze addendum. Keep `event_time_s >= 1209600` held-out test records untouched until Phase 5.
