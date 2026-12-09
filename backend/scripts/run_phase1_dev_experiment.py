"""Reproducible Phase 1 dev-period rarity experiment (synthetic + real-LANL dev-only entrypoint).

Usage (from backend/):
  python scripts/run_phase1_dev_experiment.py --mode synthetic
  python scripts/run_phase1_dev_experiment.py --mode dev-eval \\
      --events-dir ../data/events/lanl_dev \\
      --labels ../data/labels/lanl_cyber1/redteam_dev.txt \\
      --output ../data/eval/lanl_dev_tuning/experiment_results.json

All dev-period metrics are retrospective development tuning metrics because
calibrate() computes z_score and percentile against the same dev-period score
distribution (while raw_score remains strictly causal < t).

Event-level alert volumes reported here are NOT correlated cases and must NOT be
interpreted as case-level daily budget compliance (50 cases/day in correlate.yaml).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from treatgraph.contracts.config import PipelineConfig, find_repo_root, load_config
from treatgraph.detect.base import EligibleEvent, ScoreRecord
from treatgraph.detect.baseline_io import load_eligible_auth_events
from treatgraph.detect.rarity import RarityDetector, load_rarity_config
from treatgraph.detect.rarity_rolling import (
    SECONDS_PER_DAY,
    RollingRarityConfig,
    RollingRarityDetector,
    load_rolling_rarity_config,
)
from treatgraph.eval.label_join import LabelKey, load_redteam_labels

EXPERIMENTAL_PERCENTILE_THRESHOLD = 0.95
LEGACY_PERCENTILE_THRESHOLD = 0.999
CORRELATE_ZSCORE_THRESHOLD = 3.5
MIN_POLICY_WINDOW_DAYS = 7
MIN_POLICY_LAG_HOURS = 24
MAX_POLICY_LAG_HOURS = 72
DEV_DAYS = 7


@dataclass(frozen=True)
class SyntheticDataset:
    events: list[EligibleEvent]
    attack_event_ids: frozenset[str]
    composition: dict[str, Any]
    bias_analysis: dict[str, Any]


def is_policy_compliant(cfg: RollingRarityConfig) -> bool:
    """Enforce C3/ADR-001 policy bounds: window_days >= 7 and 24 <= min_lag_hours <= 72."""
    return (
        cfg.window_days >= MIN_POLICY_WINDOW_DAYS
        and MIN_POLICY_LAG_HOURS <= cfg.min_lag_hours <= MAX_POLICY_LAG_HOURS
    )


def generate_synthetic_dev_dataset(
    *,
    seed: int,
    config: PipelineConfig,
) -> SyntheticDataset:
    """Generate a deterministic train+dev synthetic authentication dataset.

    Strictly emits timestamps < config.splits.dev_end_s (no test-period events).
    """
    rng = random.Random(seed)
    dev_start_s = config.splits.dev_start_s
    dev_end_s = config.splits.dev_end_s

    events: list[EligibleEvent] = []
    attack_ids: set[str] = set()
    idx = 0

    def _add(
        ts: int,
        src: str,
        dst: str,
        user: str,
        *,
        is_attack: bool = False,
    ) -> None:
        nonlocal idx
        idx += 1
        eid = f"synthetic:auth:{idx}"
        events.append(
            EligibleEvent(
                event_id=eid,
                event_time_s=ts,
                src_host_id=src,
                dst_host_id=dst,
                user_id=user,
            )
        )
        if is_attack:
            attack_ids.add(eid)

    # 1. Steady benign baseline traffic across all 14 days (Days 0..13)
    steady_pairs = [
        (f"C{10 + i}", f"S{1 + (i % 5)}", f"U{1 + i}@DOM1") for i in range(14)
    ]
    steady_train_count = 0
    steady_dev_count = 0
    for day in range(14):
        day_base = day * SECONDS_PER_DAY
        for _ in range(180):
            src, dst, user = rng.choice(steady_pairs)
            ts = max(1, day_base + rng.randint(0, SECONDS_PER_DAY - 1))
            _add(ts, src, dst, user)
            if ts < dev_start_s:
                steady_train_count += 1
            else:
                steady_dev_count += 1

    # 2. Dormant benign pairs: active Days 0..2, silent Days 3..9, return Days 10..13
    dormant_pairs = [
        ("C101", "S90", "U101@DOM1"),
        ("C102", "S91", "U102@DOM1"),
        ("C103", "S92", "U103@DOM1"),
        ("C104", "S93", "U104@DOM1"),
    ]
    dormant_train_count = 0
    dormant_dev_count = 0
    for day in (0, 1, 2):
        for src, dst, user in dormant_pairs:
            for rep in range(3):
                ts = max(1, day * SECONDS_PER_DAY + 3600 * (rep + 1) + rng.randint(0, 600))
                _add(ts, src, dst, user)
                dormant_train_count += 1
    for day in (10, 11, 12, 13):
        for src, dst, user in dormant_pairs:
            ts = day * SECONDS_PER_DAY + rng.randint(3600, 43200)
            _add(ts, src, dst, user)
            dormant_dev_count += 1

    # 3. Synthetic lateral-movement bursts strictly inside dev [604800, 1209600)
    # Burst A: brand-new lateral hops (3 events within 20 minutes per burst)
    burst_specs = [
        (7 * SECONDS_PER_DAY + 40_000, "C20", "S201", "U2@DOM1"),
        (8 * SECONDS_PER_DAY + 25_000, "C21", "S202", "U3@DOM1"),
        (9 * SECONDS_PER_DAY + 50_000, "C22", "S203", "U4@DOM1"),
        (11 * SECONDS_PER_DAY + 15_000, "C23", "S204", "U5@DOM1"),
        (12 * SECONDS_PER_DAY + 60_000, "C24", "S205", "U6@DOM1"),
        (13 * SECONDS_PER_DAY + 30_000, "C25", "S206", "U7@DOM1"),
    ]
    novel_attack_events = 0
    for base_ts, src, dst, user in burst_specs:
        for offset in (0, 300, 900):
            ts = min(dev_end_s - 1, base_ts + offset)
            _add(ts, src, dst, user, is_attack=True)
            novel_attack_events += 1

    # Burst B: dormant compromised path (1 historical occurrence on Day 0, re-used on Day 11)
    dormant_attack_events = 0
    _add(12_000, "C26", "S207", "U8@DOM1", is_attack=False)
    for offset in (0, 240, 720):
        _add(11 * SECONDS_PER_DAY + 42_000 + offset, "C26", "S207", "U8@DOM1", is_attack=True)
        dormant_attack_events += 1

    events.sort(key=lambda ev: (ev.event_time_s, ev.event_id))
    train_count = sum(1 for ev in events if ev.event_time_s < dev_start_s)
    dev_count = sum(1 for ev in events if dev_start_s <= ev.event_time_s < dev_end_s)

    composition = {
        "total_events": len(events),
        "train_events": train_count,
        "dev_events": dev_count,
        "test_events": 0,
        "steady_benign_train": steady_train_count,
        "steady_benign_dev": steady_dev_count,
        "dormant_benign_train": dormant_train_count,
        "dormant_benign_dev": dormant_dev_count,
        "dev_attack_events": len(attack_ids),
        "dev_attack_novel_burst_events": novel_attack_events,
        "dev_attack_dormant_events": dormant_attack_events,
        "dev_attack_prevalence": round(len(attack_ids) / max(1, dev_count), 6),
    }

    bias_analysis = {
        "favours_rolling_novelty": True,
        "mechanisms": [
            (
                "Synthetic attacks are injected as short (<20 min) bursts of unseen or "
                "long-dormant pairs. Under Phase 0 expanding (no lag), the 2nd and 3rd events "
                "in a burst immediately see prior_count >= 1, lowering their raw_score. "
                "Under Phase 1 rolling with lag >= 24h (both window and global modes), all events "
                "in the burst remain protected from contaminating the baseline."
            ),
            (
                "Synthetic benign traffic contains only 14 steady pairs and 4 dormant pairs, "
                "so background benign first-seen rate in dev is lower than real enterprise "
                "authentication telemetry (which has high long-tail benign novelty)."
            ),
            (
                "Dormant benign pairs returning after >7 days penalize first_seen_mode='window' "
                "relative to 'global', creating a synthetic trade-off controlled by the chosen "
                "count of dormant benign vs attack events."
            ),
        ],
        "implication": (
            "Synthetic results verify temporal/lag mechanics and sensitivity but do NOT "
            "establish operational detection accuracy or empirical optimality on real LANL telemetry."
        ),
    }
    return SyntheticDataset(
        events=events,
        attack_event_ids=frozenset(attack_ids),
        composition=composition,
        bias_analysis=bias_analysis,
    )


def _threshold_metrics_entry(
    y_true: list[int],
    y_pred: list[int],
    *,
    name: str,
    metric_field: str,
    threshold: float,
    role: str,
    dev_days: int,
) -> dict[str, Any]:
    prec, rec_val, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="binary",
        zero_division=0,
    )
    if y_true:
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    else:
        tn = fp = fn = tp = 0
    alerts = int(sum(y_pred))
    return {
        "threshold_name": name,
        "metric_field": metric_field,
        "threshold": threshold,
        "role": role,
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "alert_count": alerts,
        "alerts_per_day": round(alerts / max(1, dev_days), 4),
        "precision": round(float(prec), 6),
        "recall": round(float(rec_val), 6),
        "f1": round(float(f1), 6),
    }


def _compute_eval_metrics(
    scores: list[ScoreRecord],
    positive_ids: frozenset[str],
    *,
    dev_days: int,
) -> dict[str, Any]:
    y_true = [1 if rec.event_id in positive_ids else 0 for rec in scores]
    y_raw = [rec.raw_score for rec in scores]
    n_pos = sum(y_true)
    n_total = len(y_true)

    if 0 < n_pos < n_total:
        roc_auc = round(float(roc_auc_score(y_true, y_raw)), 6)
        avg_prec = round(float(average_precision_score(y_true, y_raw)), 6)
    else:
        roc_auc = None
        avg_prec = None

    by_threshold = {
        "percentile_0.9500": _threshold_metrics_entry(
            y_true,
            [1 if rec.percentile >= EXPERIMENTAL_PERCENTILE_THRESHOLD else 0 for rec in scores],
            name="percentile_0.9500",
            metric_field="percentile",
            threshold=EXPERIMENTAL_PERCENTILE_THRESHOLD,
            role="experimental_diagnostic",
            dev_days=dev_days,
        ),
        "percentile_0.9990": _threshold_metrics_entry(
            y_true,
            [1 if rec.percentile >= LEGACY_PERCENTILE_THRESHOLD else 0 for rec in scores],
            name="percentile_0.9990",
            metric_field="percentile",
            threshold=LEGACY_PERCENTILE_THRESHOLD,
            role="legacy_architecture_threshold",
            dev_days=dev_days,
        ),
        "z_score_3.5000": _threshold_metrics_entry(
            y_true,
            [1 if rec.z_score >= CORRELATE_ZSCORE_THRESHOLD else 0 for rec in scores],
            name="z_score_3.5000",
            metric_field="z_score",
            threshold=CORRELATE_ZSCORE_THRESHOLD,
            role="adr002_correlate_precursor",
            dev_days=dev_days,
        ),
    }

    return {
        "dev_events_scored": n_total,
        "positive_events": n_pos,
        "roc_auc": roc_auc,
        "average_precision": avg_prec,
        "by_threshold": by_threshold,
    }


def _compute_tie_diagnostics(
    scores: list[ScoreRecord],
    positive_ids: frozenset[str],
) -> dict[str, Any]:
    """Inspect max raw_score ties and bisect_right percentile saturation."""
    if not scores:
        return {}
    raw_vals = [rec.raw_score for rec in scores]
    max_raw = max(raw_vals)
    tied_max = [rec for rec in scores if rec.raw_score == max_raw]
    tied_pos = sum(1 for rec in tied_max if rec.event_id in positive_ids)
    tied_neg = len(tied_max) - tied_pos
    mean_raw = sum(raw_vals) / len(raw_vals)
    var_raw = sum((val - mean_raw) ** 2 for val in raw_vals) / len(raw_vals)
    std_raw = var_raw ** 0.5
    max_z = max(rec.z_score for rec in scores)
    return {
        "dev_events_total": len(scores),
        "calibration_mean_raw_score": round(mean_raw, 6),
        "calibration_std_raw_score": round(std_raw, 6),
        "max_raw_score": round(max_raw, 6),
        "max_z_score": round(max_z, 6),
        "count_tied_at_max_raw_score": len(tied_max),
        "positives_tied_at_max_raw_score": tied_pos,
        "benign_tied_at_max_raw_score": tied_neg,
        "percentile_assigned_at_max_via_bisect_right": tied_max[0].percentile,
        "alerts_at_percentile_0_999": sum(
            1 for rec in scores if rec.percentile >= LEGACY_PERCENTILE_THRESHOLD
        ),
        "alerts_at_z_score_3_5": sum(
            1 for rec in scores if rec.z_score >= CORRELATE_ZSCORE_THRESHOLD
        ),
    }


def _build_policy_eligible_grid() -> list[RollingRarityConfig]:
    """Restricted policy-compliant grid (window_days >= 7, 24 <= min_lag_hours <= 72)."""
    candidates: list[RollingRarityConfig] = []
    for min_lag_hours in (24, 48):
        for first_seen_mode in ("window", "global"):
            for first_seen_weight in (0.4, 0.6, 0.8):
                for freq_smoothing in (1.0, 2.0):
                    candidates.append(
                        RollingRarityConfig(
                            window_days=7,
                            min_lag_hours=min_lag_hours,
                            first_seen_mode=first_seen_mode,
                            first_seen_weight=first_seen_weight,
                            freq_smoothing=freq_smoothing,
                        )
                    )
    return candidates


def _build_diagnostic_ablations() -> list[RollingRarityConfig]:
    """Exploratory ablations that violate C3 bounds (never eligible for final selection)."""
    ablations: list[RollingRarityConfig] = [
        RollingRarityConfig(
            window_days=7,
            min_lag_hours=0,
            first_seen_mode="window",
            first_seen_weight=0.6,
            freq_smoothing=1.0,
        ),
        RollingRarityConfig(
            window_days=7,
            min_lag_hours=0,
            first_seen_mode="global",
            first_seen_weight=0.6,
            freq_smoothing=1.0,
        ),
    ]
    for first_seen_mode in ("window", "global"):
        for first_seen_weight in (0.4, 0.6, 0.8):
            for freq_smoothing in (1.0, 2.0):
                ablations.append(
                    RollingRarityConfig(
                        window_days=3,
                        min_lag_hours=24,
                        first_seen_mode=first_seen_mode,
                        first_seen_weight=first_seen_weight,
                        freq_smoothing=freq_smoothing,
                    )
                )
    return ablations


def _evaluate_candidates(
    *,
    train_events: list[EligibleEvent],
    dev_events: list[EligibleEvent],
    positive_ids: frozenset[str],
    seed: int,
    eligible_configs: list[RollingRarityConfig],
    ablation_configs: list[RollingRarityConfig],
    include_phase0_reference: bool = True,
) -> dict[str, Any]:
    phase0_entry: dict[str, Any] | None = None
    if include_phase0_reference:
        p0_cfg = load_rarity_config()
        p0_det = RarityDetector()
        t0 = time.perf_counter()
        fitted_0 = p0_det.fit(train_events, p0_cfg, seed=seed)
        _, calib_scores_0 = p0_det.calibrate(fitted_0, dev_events)
        elapsed_0 = round(time.perf_counter() - t0, 6)
        phase0_entry = {
            "candidate_id": "phase0_expanding_reference",
            "detector": "rarity",
            "policy_eligible": False,
            "role": "frozen_phase0_reference",
            "config": p0_cfg.model_dump(),
            "runtime_seconds": elapsed_0,
            "metrics": _compute_eval_metrics(calib_scores_0, positive_ids, dev_days=DEV_DAYS),
            "tie_diagnostics": _compute_tie_diagnostics(calib_scores_0, positive_ids),
        }

    r_det = RollingRarityDetector()

    def _run_group(
        configs: list[RollingRarityConfig],
        prefix: str,
        *,
        expected_eligible: bool,
    ) -> list[dict[str, Any]]:
        entries: list[dict[str, Any]] = []
        for idx, cand in enumerate(configs, start=1):
            compliant = is_policy_compliant(cand)
            if compliant != expected_eligible:
                raise ValueError(
                    f"Candidate {cand.model_dump()} policy compliance mismatch: "
                    f"expected {expected_eligible}, got {compliant}"
                )
            t0 = time.perf_counter()
            fitted = r_det.fit(train_events, cand, seed=seed)
            _, calib_scores = r_det.calibrate(fitted, dev_events)
            elapsed = round(time.perf_counter() - t0, 6)
            entries.append(
                {
                    "candidate_id": f"{prefix}_{idx:02d}",
                    "detector": "rarity_rolling",
                    "policy_eligible": compliant,
                    "config": cand.model_dump(),
                    "runtime_seconds": elapsed,
                    "metrics": _compute_eval_metrics(calib_scores, positive_ids, dev_days=DEV_DAYS),
                    "tie_diagnostics": _compute_tie_diagnostics(calib_scores, positive_ids),
                }
            )
        return entries

    eligible_entries = _run_group(
        eligible_configs,
        "phase1_eligible",
        expected_eligible=True,
    )
    ablation_entries = _run_group(
        ablation_configs,
        "phase1_ablation",
        expected_eligible=False,
    )

    def _selection_key(entry: dict[str, Any]) -> tuple[float, float, float, float, int]:
        m = entry["metrics"]
        cfg = entry["config"]
        z_f1 = float(m["by_threshold"]["z_score_3.5000"]["f1"])
        exp_f1 = float(m["by_threshold"]["percentile_0.9500"]["f1"])
        ap = float(m["average_precision"] or 0.0)
        auc = float(m["roc_auc"] or 0.0)
        is_provisional_default = int(
            cfg["window_days"] == 7
            and cfg["min_lag_hours"] == 24
            and cfg["first_seen_mode"] == "window"
            and cfg["first_seen_weight"] == 0.6
            and cfg["freq_smoothing"] == 1.0
        )
        return (z_f1, exp_f1, ap, auc, is_provisional_default)

    selected = max(eligible_entries, key=_selection_key)
    return {
        "phase0_reference": phase0_entry,
        "eligible_candidates": eligible_entries,
        "diagnostic_ablations": ablation_entries,
        "selected_candidate": selected,
    }


def run_synthetic_mode(
    *,
    config: PipelineConfig,
    seed: int,
    output_path: Path,
) -> dict[str, Any]:
    """Run the reproducible synthetic Phase 0 vs Phase 1 dev-tuning experiment."""
    dataset = generate_synthetic_dev_dataset(seed=seed, config=config)
    dev_start_s = config.splits.dev_start_s
    dev_end_s = config.splits.dev_end_s

    train_events = [ev for ev in dataset.events if ev.event_time_s < dev_start_s]
    dev_events = [ev for ev in dataset.events if dev_start_s <= ev.event_time_s < dev_end_s]
    eligible_configs = _build_policy_eligible_grid()
    ablation_configs = _build_diagnostic_ablations()

    eval_out = _evaluate_candidates(
        train_events=train_events,
        dev_events=dev_events,
        positive_ids=dataset.attack_event_ids,
        seed=seed,
        eligible_configs=eligible_configs,
        ablation_configs=ablation_configs,
        include_phase0_reference=True,
    )

    provisional_cfg = load_rolling_rarity_config().model_dump()
    provisional_entry = next(
        (c for c in eval_out["eligible_candidates"] if c["config"] == provisional_cfg),
        None,
    )

    payload: dict[str, Any] = {
        "experiment_name": "phase1_synthetic_dev_tuning",
        "is_synthetic": True,
        "is_retrospective_dev_tuning": True,
        "event_level_only_note": (
            "All alert counts and daily alert volumes are event-level only; case correlation "
            "and the 50-case/day analyst budget are not implemented in this snapshot."
        ),
        "retrospective_note": (
            "Dev-period percentile and z_score metrics use FrozenCalibrationStats computed "
            "across the same dev_events distribution; raw_score remains strictly causal (< t)."
        ),
        "seed": seed,
        "splits": config.splits.model_dump(),
        "search_scope": "restricted_grid",
        "policy_constraints": {
            "min_window_days": MIN_POLICY_WINDOW_DAYS,
            "min_lag_hours_range": [MIN_POLICY_LAG_HOURS, MAX_POLICY_LAG_HOURS],
            "source": "docs/review_remediation_checklist.md (C3) & configs/base.yaml",
            "note": (
                "Exploratory ablations with window_days < 7 or min_lag_hours < 24 are retained "
                "under diagnostic_ablations (policy_eligible=false) and excluded from selection."
            ),
        },
        "thresholds": {
            "percentile_0.9500": {
                "value": EXPERIMENTAL_PERCENTILE_THRESHOLD,
                "role": "experimental_diagnostic",
                "justification": (
                    "Synthetic ablation threshold (~5% event rate) to inspect separation across "
                    "small dev sets; never used as an operational alert threshold."
                ),
            },
            "percentile_0.9990": {
                "value": LEGACY_PERCENTILE_THRESHOLD,
                "role": "legacy_architecture_threshold",
                "source": "TreatGraph System Architecture Specification p. 5",
            },
            "z_score_3.5000": {
                "value": CORRELATE_ZSCORE_THRESHOLD,
                "role": "adr002_correlate_precursor",
                "source": "ADR-002 & configs/correlate.yaml (alert_selection.mode=rolling_zscore, min_z_score=3.5)",
            },
        },
        "selection_criteria": (
            "Restricted strictly to policy_eligible=true candidates (window_days >= 7, "
            "24 <= min_lag_hours <= 72). Maximize F1 at z_score >= 3.5, tie-breaking by "
            "F1 at percentile >= 0.95, average_precision, roc_auc, and provisional alignment."
        ),
        "semantic_correction_impact": (
            "With lag-aware global_first_seen (< t - lag), <24h burst attack repeats are no "
            "longer suppressed inside the lag interval under first_seen_mode='global'. Thus "
            "first_seen_mode='global' retains full recall on <24h bursts while continuing to "
            "suppress dormant benign pairs, outperforming first_seen_mode='window' on this "
            "synthetic dataset. Real-LANL dev tuning is still required before modifying the "
            "provisional YAML defaults."
        ),
        "dataset_composition": dataset.composition,
        "synthetic_bias_analysis": dataset.bias_analysis,
        "phase0_reference": eval_out["phase0_reference"],
        "provisional_yaml_config": provisional_entry,
        "selected_policy_eligible_candidate": eval_out["selected_candidate"],
        "eligible_candidate_count": len(eligible_configs),
        "diagnostic_ablation_count": len(ablation_configs),
        "eligible_candidates": eval_out["eligible_candidates"],
        "diagnostic_ablations": eval_out["diagnostic_ablations"],
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def run_dev_eval_mode(
    *,
    config: PipelineConfig,
    events_dir: Path,
    labels_path: Path,
    rarity_config_path: Path | None,
    seed: int,
    batch_size: int,
    output_path: Path,
) -> dict[str, Any]:
    """Run development-only evaluation on user-prepared dev events & dev labels.

    Enforces strict leakage guard: aborts if any event or label timestamp >= dev_end_s.
    """
    dev_start_s = config.splits.dev_start_s
    dev_end_s = config.splits.dev_end_s

    loaded = load_eligible_auth_events(events_dir, batch_size=batch_size)
    leaked_events = [ev.event_time_s for ev in loaded.eligible_events if ev.event_time_s >= dev_end_s]
    if leaked_events:
        raise ValueError(
            f"LEAKAGE_CHECK: Found {len(leaked_events)} events with event_time_s >= dev_end_s ({dev_end_s}). "
            "Prepare a dev-only input subset (< dev_end_s) before running dev-eval."
        )

    total_labels, label_counts = load_redteam_labels(labels_path)
    leaked_labels = [k[0] for k in label_counts if k[0] >= dev_end_s]
    if leaked_labels:
        raise ValueError(
            f"LEAKAGE_CHECK: Found {len(leaked_labels)} label keys with event_time_s >= dev_end_s ({dev_end_s}). "
            "Do not pass held-out test labels to dev-eval."
        )

    label_keys: set[LabelKey] = set(label_counts.keys())
    positive_ids = frozenset(
        ev.event_id
        for ev in loaded.eligible_events
        if dev_start_s <= ev.event_time_s < dev_end_s
        and (ev.event_time_s, ev.user_id, ev.src_host_id, ev.dst_host_id) in label_keys
    )

    train_events = [ev for ev in loaded.eligible_events if ev.event_time_s < dev_start_s]
    dev_events = [ev for ev in loaded.eligible_events if dev_start_s <= ev.event_time_s < dev_end_s]

    if rarity_config_path is not None:
        loaded_cfg = load_rolling_rarity_config(rarity_config_path)
        if not is_policy_compliant(loaded_cfg):
            raise ValueError(
                f"Policy violation in {rarity_config_path}: require window_days >= {MIN_POLICY_WINDOW_DAYS} "
                f"and {MIN_POLICY_LAG_HOURS} <= min_lag_hours <= {MAX_POLICY_LAG_HOURS}."
            )
        eligible_configs = [loaded_cfg]
        ablation_configs: list[RollingRarityConfig] = []
    else:
        eligible_configs = _build_policy_eligible_grid()
        ablation_configs = []

    eval_out = _evaluate_candidates(
        train_events=train_events,
        dev_events=dev_events,
        positive_ids=positive_ids,
        seed=seed,
        eligible_configs=eligible_configs,
        ablation_configs=ablation_configs,
        include_phase0_reference=True,
    )

    payload: dict[str, Any] = {
        "experiment_name": "phase1_real_dev_tuning",
        "is_synthetic": False,
        "is_retrospective_dev_tuning": True,
        "seed": seed,
        "splits": config.splits.model_dump(),
        "events_dir": events_dir.as_posix(),
        "labels_path": labels_path.as_posix(),
        "total_label_records_read": total_labels,
        "matched_dev_positive_events": len(positive_ids),
        "train_events": len(train_events),
        "dev_events": len(dev_events),
        "phase0_reference": eval_out["phase0_reference"],
        "selected_policy_eligible_candidate": eval_out["selected_candidate"],
        "eligible_candidates": eval_out["eligible_candidates"],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 1 reproducible dev-period rarity experiment")
    parser.add_argument(
        "--mode",
        choices=("synthetic", "dev-eval"),
        default="synthetic",
        help="synthetic (self-contained benchmark) or dev-eval (real dev-only Parquet + dev labels)",
    )
    parser.add_argument("--config", type=Path, default=None, help="Base YAML config (default: configs/base.yaml)")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic seed (default: 42)")
    parser.add_argument("--events-dir", type=Path, default=None, help="Normalized dev-only events dir (dev-eval)")
    parser.add_argument("--labels", type=Path, default=None, help="Dev-only redteam labels path (dev-eval)")
    parser.add_argument("--rarity-config", type=Path, default=None, help="Single rolling YAML config (dev-eval)")
    parser.add_argument("--batch-size", type=int, default=50_000, help="Parquet batch size (dev-eval)")
    parser.add_argument("--output", type=Path, default=None, help="JSON output report path")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    repo_root = find_repo_root()
    config = load_config(args.config)

    if args.mode == "synthetic":
        out_path = args.output or (
            repo_root / "data" / "eval" / "phase1_synthetic_dev" / "experiment_results.json"
        )
        payload = run_synthetic_mode(config=config, seed=args.seed, output_path=out_path)
        sel = payload["selected_policy_eligible_candidate"]
        prov = payload["provisional_yaml_config"]
        p0 = payload["phase0_reference"]
        print(
            json.dumps(
                {
                    "mode": "synthetic",
                    "is_synthetic": True,
                    "output": out_path.as_posix(),
                    "phase0_metrics": p0["metrics"]["by_threshold"],
                    "provisional_yaml_metrics": prov["metrics"]["by_threshold"] if prov else None,
                    "provisional_tie_diagnostics": prov["tie_diagnostics"] if prov else None,
                    "selected_policy_eligible_config": sel["config"],
                    "selected_metrics": sel["metrics"]["by_threshold"],
                    "selected_avg_precision": sel["metrics"]["average_precision"],
                    "selected_roc_auc": sel["metrics"]["roc_auc"],
                },
                indent=2,
            )
        )
        return 0

    if args.events_dir is None or args.labels is None:
        raise SystemExit("--events-dir and --labels are required in dev-eval mode")
    out_path = args.output or (
        repo_root / "data" / "eval" / "phase1_real_dev" / "experiment_results.json"
    )
    payload = run_dev_eval_mode(
        config=config,
        events_dir=args.events_dir,
        labels_path=args.labels,
        rarity_config_path=args.rarity_config,
        seed=args.seed,
        batch_size=args.batch_size,
        output_path=out_path,
    )
    print(
        json.dumps(
            {
                "mode": "dev-eval",
                "output": out_path.as_posix(),
                "selected": payload["selected_policy_eligible_candidate"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
