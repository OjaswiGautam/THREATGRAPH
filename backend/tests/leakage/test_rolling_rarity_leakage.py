"""Phase 1 rolling-rarity temporal, lag, calibration, and split-isolation leakage tests."""

from __future__ import annotations

import json
import random
from pathlib import Path

from treatgraph.contracts.config import load_config
from treatgraph.detect.base import EligibleEvent
from treatgraph.detect.baseline_io import run_rarity_baseline_pipeline
from treatgraph.detect.rarity_rolling import (
    SECONDS_PER_DAY,
    SECONDS_PER_HOUR,
    RollingRarityConfig,
    RollingRarityDetector,
    load_rolling_rarity_config,
)
from treatgraph.ingest.lanl_auth import ingest_lanl_auth


def _ev(
    eid: str,
    ts: int,
    src: str = "C1",
    dst: str = "C2",
    user: str | None = "U1@DOM1",
) -> EligibleEvent:
    return EligibleEvent(
        event_id=eid,
        event_time_s=ts,
        src_host_id=src,
        dst_host_id=dst,
        user_id=user,
    )


def test_rolling_future_perturbation_and_shuffle_invariance() -> None:
    """Perturbing or shuffling events at >= T must not change scores at < T for the same artifact."""
    rcfg = load_rolling_rarity_config()
    det = RollingRarityDetector()
    fitted = det.fit([_ev("tr1", 10, "C1", "C2", "U1")], rcfg, seed=42)
    calibrated, _ = det.calibrate(fitted, [_ev("cal1", 604800, "C1", "C2", "U1")])

    cutoff = 1209700
    past = [
        _ev("e1", 1209600, "C1", "C2", "U1"),
        _ev("e2", 1209605, "C3", "C4", "U2"),
    ]
    future_a = [
        _ev("f1", cutoff, "C1", "C2", "U1"),
        _ev("f2", cutoff + 100, "C9", "C10", "U9"),
    ]
    future_b = [
        _ev("f3", cutoff + 50, "C3", "C4", "U2"),
        _ev("f1", cutoff, "C1", "C2", "U1"),
        _ev("f4", cutoff + 90_000, "C1", "C2", "U1"),
    ]
    random.Random(99).shuffle(future_b)

    scores_a = [s for s in det.score(calibrated, [*past, *future_a]) if s.event_time_s < cutoff]
    scores_b = [s for s in det.score(calibrated, [*past, *future_b]) if s.event_time_s < cutoff]
    assert scores_a == scores_b


def test_rolling_same_timestamp_isolation_across_stages() -> None:
    """Events sharing the exact integer timestamp must never affect each other's scores."""
    for first_seen_mode in ("window", "global"):
        cfg_nolag = RollingRarityConfig(
            window_days=7,
            min_lag_hours=0,
            first_seen_mode=first_seen_mode,
        )
        det = RollingRarityDetector()
        fitted = det.fit([_ev("tr1", 10, "C1", "C2", "U1")], cfg_nolag, seed=42)

        calib_ties = [
            _ev("c_a", 604800, "C7", "C8", "U7"),
            _ev("c_b", 604800, "C7", "C8", "U7"),
            _ev("c_next", 604801, "C7", "C8", "U7"),
        ]
        calibrated, calib_scores = det.calibrate(fitted, calib_ties)
        calib_by_id = {s.event_id: s for s in calib_scores}
        assert calib_by_id["c_a"].raw_score == calib_by_id["c_b"].raw_score
        assert calib_by_id["c_a"].reasons_json == calib_by_id["c_b"].reasons_json
        assert calib_by_id["c_next"].raw_score < calib_by_id["c_a"].raw_score

        test_ties = [
            _ev("t_a", 1209600, "C9", "C10", "U9"),
            _ev("t_b", 1209600, "C9", "C10", "U9"),
            _ev("t_next", 1209601, "C9", "C10", "U9"),
        ]
        fwd = det.score(calibrated, test_ties)
        shuf_in = list(test_ties)
        random.Random(7).shuffle(shuf_in)
        shuf = det.score(calibrated, shuf_in)
        assert fwd == shuf

        by_id = {s.event_id: s for s in fwd}
        assert by_id["t_a"].raw_score == by_id["t_b"].raw_score
        assert by_id["t_a"].reasons_json == by_id["t_b"].reasons_json
        assert by_id["t_next"].raw_score < by_id["t_a"].raw_score


def test_rolling_exact_window_expiration_boundaries_with_and_without_lag() -> None:
    """Verify [t - lag - window, t - lag) inclusive lower bound and full counter eviction."""
    det = RollingRarityDetector()
    window_s = 7 * SECONDS_PER_DAY
    lag_s = 24 * SECONDS_PER_HOUR

    for lag_hours, effective_lag_s in ((0, 0), (24, lag_s)):
        cfg = RollingRarityConfig(window_days=7, min_lag_hours=lag_hours, first_seen_mode="window")
        tau = 100
        fitted = det.fit([_ev("tr1", tau, "C1", "C2", "U1")], cfg, seed=42)

        # Exact inclusive lower boundary: t - lag - window == tau -> still active
        t_inclusive = tau + effective_lag_s + window_s
        s_in = det.score(fitted, [_ev("at_lower", t_inclusive, "C1", "C2", "U1")])[0]
        r_in = json.loads(s_in.reasons_json)
        assert r_in["src_dst"]["window_prior_count"] == 1
        assert r_in["user_dst"]["window_prior_count"] == 1
        assert r_in["src_dst"]["window_first_seen"] is False

        # One second later: tau < t - lag - window -> expired and evicted from all counters
        t_expired = t_inclusive + 1
        s_out = det.score(fitted, [_ev("past_lower", t_expired, "C1", "C2", "U1")])[0]
        r_out = json.loads(s_out.reasons_json)
        assert r_out["src_dst"]["window_prior_count"] == 0
        assert r_out["user_dst"]["window_prior_count"] == 0
        assert r_out["src_dst"]["window_first_seen"] is True
        assert r_out["user_dst"]["window_first_seen"] is True
        # Global history persists after rolling-window expiration
        assert r_out["src_dst"]["global_first_seen"] is False
        assert r_out["user_dst"]["global_first_seen"] is False


def test_rolling_exact_lag_promotion_boundaries() -> None:
    """Verify [t - lag - window, t - lag) exclusive upper boundary (exact t = tau + lag excluded)."""
    cfg = RollingRarityConfig(window_days=7, min_lag_hours=24, first_seen_mode="window")
    det = RollingRarityDetector()
    lag_s = 24 * SECONDS_PER_HOUR
    tau = 1_000

    fitted = det.fit([_ev("tr1", tau, "C1", "C2", "U1")], cfg, seed=42)

    s_before = det.score(fitted, [_ev("before_lag", tau + lag_s - 1, "C1", "C2", "U1")])[0]
    s_exact = det.score(fitted, [_ev("exact_lag", tau + lag_s, "C1", "C2", "U1")])[0]
    s_after = det.score(fitted, [_ev("after_lag", tau + lag_s + 1, "C1", "C2", "U1")])[0]

    assert json.loads(s_before.reasons_json)["src_dst"]["window_prior_count"] == 0
    assert json.loads(s_exact.reasons_json)["src_dst"]["window_prior_count"] == 0
    assert json.loads(s_after.reasons_json)["src_dst"]["window_prior_count"] == 1


def test_global_first_seen_respects_lag_boundary_and_persists_after_expiration() -> None:
    """Global first-seen must ignore observations inside [t - lag, t) and retain after expiry."""
    det = RollingRarityDetector()
    lag_s = 24 * SECONDS_PER_HOUR
    window_s = 7 * SECONDS_PER_DAY
    tau = 100

    for mode in ("window", "global"):
        cfg = RollingRarityConfig(
            window_days=7,
            min_lag_hours=24,
            first_seen_mode=mode,
            first_seen_weight=0.6,
        )
        fitted = det.fit([_ev("tr1", tau, "C1", "C2", "U1")], cfg, seed=42)
        assert ("C1", "C2") not in fitted.snapshot.global_src_seen
        assert ("U1@DOM1", "C2") not in fitted.snapshot.global_user_seen
        assert len(fitted.snapshot.lag_entries) == 1

        # Before and at exact lag boundary: observation must not influence global_first_seen or raw_score
        for tag, ts in (("before_lag", tau + lag_s - 1), ("exact_lag", tau + lag_s)):
            s = det.score(fitted, [_ev(tag, ts, "C1", "C2", "U1")])[0]
            r = json.loads(s.reasons_json)
            assert r["src_dst"]["window_prior_count"] == 0
            assert r["src_dst"]["global_first_seen"] is True
            assert r["user_dst"]["global_first_seen"] is True
            assert s.raw_score == 1.0

        # Strictly after lag boundary (tau < t - lag): promoted to both window and global history
        s_after = det.score(fitted, [_ev("after_lag", tau + lag_s + 1, "C1", "C2", "U1")])[0]
        r_after = json.loads(s_after.reasons_json)
        assert r_after["src_dst"]["window_prior_count"] == 1
        assert r_after["src_dst"]["global_first_seen"] is False
        assert r_after["user_dst"]["global_first_seen"] is False
        assert s_after.raw_score < 1.0

        # After rolling window expires (even with a multi-week jump directly from fit):
        # rolling count drops to 0, while global history retains the lag-eligible pair.
        t_expired = tau + lag_s + window_s + 500
        s_exp = det.score(fitted, [_ev("after_expire", t_expired, "C1", "C2", "U1")])[0]
        r_exp = json.loads(s_exp.reasons_json)
        assert r_exp["src_dst"]["window_prior_count"] == 0
        assert r_exp["user_dst"]["window_prior_count"] == 0
        assert r_exp["src_dst"]["window_first_seen"] is True
        assert r_exp["src_dst"]["global_first_seen"] is False
        assert r_exp["user_dst"]["global_first_seen"] is False
        if mode == "global":
            # w_first * 0.0 + (1 - w_first) * 1.0 == 0.4
            assert abs(s_exp.raw_score - 0.4) < 1e-9
        else:
            assert s_exp.raw_score == 1.0


def test_zero_lag_global_first_seen_is_strictly_causal() -> None:
    """With min_lag_hours=0, global_first_seen updates strictly for < t and persists after expiry."""
    cfg = RollingRarityConfig(
        window_days=7,
        min_lag_hours=0,
        first_seen_mode="global",
        first_seen_weight=0.6,
    )
    det = RollingRarityDetector()
    window_s = 7 * SECONDS_PER_DAY
    fitted = det.fit([_ev("tr1", 100, "C1", "C2", "U1")], cfg, seed=42)
    assert ("C1", "C2") in fitted.snapshot.global_src_seen

    events = [
        _ev("same_sec_a", 200, "C3", "C4", "U3"),
        _ev("same_sec_b", 200, "C3", "C4", "U3"),
        _ev("next_sec", 201, "C3", "C4", "U3"),
        _ev("after_exp", 200 + window_s + 10, "C3", "C4", "U3"),
    ]
    by_id = {s.event_id: json.loads(s.reasons_json) for s in det.score(fitted, events)}
    assert by_id["same_sec_a"]["src_dst"]["global_first_seen"] is True
    assert by_id["same_sec_b"]["src_dst"]["global_first_seen"] is True
    assert by_id["next_sec"]["src_dst"]["global_first_seen"] is False
    assert by_id["after_exp"]["src_dst"]["window_prior_count"] == 0
    assert by_id["after_exp"]["src_dst"]["global_first_seen"] is False


def test_frozen_calibration_stats_during_test_scoring() -> None:
    """Test-period events must never mutate artifact snapshot or frozen calibration stats."""
    rcfg = load_rolling_rarity_config()
    det = RollingRarityDetector()
    train = [_ev("tr1", 10, "C1", "C2", "U1"), _ev("tr2", 20, "C1", "C2", "U1")]
    calib = [_ev("c1", 604800, "C1", "C2", "U1"), _ev("c2", 604805, "C3", "C4", "U2")]

    fitted = det.fit(train, rcfg, seed=42)
    fitted_snap_before = fitted.snapshot
    calibrated, _ = det.calibrate(fitted, calib)
    assert fitted.snapshot == fitted_snap_before

    frozen_calib = calibrated.calibration
    frozen_snap = calibrated.snapshot

    test_small = [_ev("te1", 1209600, "C1", "C2", "U1")]
    test_large = [
        _ev("te1", 1209600, "C1", "C2", "U1"),
        _ev("te2", 1209700, "C5", "C6", "U3"),
        _ev("te3", 1300000, "C7", "C8", "U4"),
    ]
    scores_small = det.score(calibrated, test_small)
    scores_large = det.score(calibrated, test_large)

    assert calibrated.calibration == frozen_calib
    assert calibrated.snapshot == frozen_snap
    assert scores_small[0] == scores_large[0]


def test_dev_tuning_and_calibration_independent_of_test_modifications(tmp_path: Path) -> None:
    """Changing or adding test-period events must not alter dev calibration scores or estimates."""
    cfg = load_config()
    rcfg = load_rolling_rarity_config()
    shared_lines = [
        "10,U1@DOM1,U1@DOM1,C1,C2,Kerberos,Network,LogOn,Success\n",
        "604800,U1@DOM1,U1@DOM1,C1,C2,Kerberos,Network,LogOn,Success\n",
        "700000,U2@DOM1,U2@DOM1,C3,C4,Kerberos,Network,LogOn,Success\n",
    ]
    test_lines_b = [
        "1209600,U9@DOM1,U9@DOM1,C9,C10,NTLM,Network,LogOn,Fail\n",
        "1300000,U10@DOM1,U10@DOM1,C11,C12,NTLM,Network,LogOn,Fail\n",
    ]

    reports: list[dict[str, object]] = []
    for label, extra in (("dev_only", []), ("with_test", test_lines_b)):
        auth_file = tmp_path / f"auth_{label}.txt"
        auth_file.write_text("".join([*shared_lines, *extra]), encoding="utf-8")
        events_dir = tmp_path / f"events_{label}"
        ingest_lanl_auth(
            auth_path=auth_file,
            events_output_dir=events_dir,
            quarantine_output_dir=tmp_path / f"quar_{label}",
            config=cfg,
            run_id=f"ing-{label}",
        )
        run_rarity_baseline_pipeline(
            events_dir=events_dir,
            scores_output_dir=tmp_path / f"scores_{label}",
            report_dir=tmp_path / f"reports_{label}",
            config=cfg,
            rarity_config=rcfg,
            run_id=f"roll-{label}",
        )
        reports.append(
            json.loads(
                (tmp_path / f"reports_{label}" / "daily_volume_report.json").read_text(
                    encoding="utf-8"
                )
            )
        )

    assert reports[0]["calibration_estimates"] == reports[1]["calibration_estimates"]


def test_rolling_state_transitions_across_train_calib_and_test() -> None:
    """Verify pending lag observations, promotion, global history, and expiry across splits."""
    cfg = RollingRarityConfig(window_days=7, min_lag_hours=24, first_seen_mode="global")
    det = RollingRarityDetector()
    lag_s = 24 * SECONDS_PER_HOUR
    window_s = 7 * SECONDS_PER_DAY

    late_train_ts = 604800 - 3600
    early_train_ts = 10
    train = [
        _ev("tr_early", early_train_ts, "C1", "C2", "U1"),
        _ev("tr_early_pure", early_train_ts, "C11", "C12", "U11"),
        _ev("tr_late", late_train_ts, "C3", "C4", "U2"),
    ]
    fitted = det.fit(train, cfg, seed=42)
    # Late training observation remains pending in snapshot.lag_entries, absent from global history
    assert ("C3", "C4") not in fitted.snapshot.global_src_seen
    assert any(entry[1] == ("C3", "C4") for entry in fitted.snapshot.lag_entries)
    assert ("C1", "C2") in fitted.snapshot.global_src_seen

    late_calib_ts = 1209600 - 3600
    calib = [
        _ev("cal_start", 604800, "C3", "C4", "U2"),
        _ev("cal_early_tr_check", 604800, "C1", "C2", "U1"),
        _ev("cal_late_tr_promoted", late_train_ts + lag_s + 1, "C3", "C4", "U2"),
        _ev("cal_early_tr_expired", early_train_ts + lag_s + window_s + 1, "C11", "C12", "U11"),
        _ev("cal_late", late_calib_ts, "C5", "C6", "U5"),
    ]
    calibrated, calib_scores = det.calibrate(fitted, calib)
    cal_by_id = {s.event_id: json.loads(s.reasons_json) for s in calib_scores}

    assert cal_by_id["cal_start"]["src_dst"]["window_prior_count"] == 0
    assert cal_by_id["cal_start"]["src_dst"]["global_first_seen"] is True
    assert cal_by_id["cal_early_tr_check"]["src_dst"]["window_prior_count"] == 1
    assert cal_by_id["cal_early_tr_check"]["src_dst"]["global_first_seen"] is False
    assert cal_by_id["cal_late_tr_promoted"]["src_dst"]["window_prior_count"] == 1
    assert cal_by_id["cal_late_tr_promoted"]["src_dst"]["global_first_seen"] is False
    assert cal_by_id["cal_early_tr_expired"]["src_dst"]["window_prior_count"] == 0
    assert cal_by_id["cal_early_tr_expired"]["src_dst"]["global_first_seen"] is False

    # Late calibration observation remains pending in calibrated.snapshot.lag_entries
    assert ("C5", "C6") not in calibrated.snapshot.global_src_seen
    assert any(entry[1] == ("C5", "C6") for entry in calibrated.snapshot.lag_entries)

    test = [
        _ev("te_start", 1209600, "C5", "C6", "U5"),
        _ev("te_late_cal_promoted", late_calib_ts + lag_s + 1, "C5", "C6", "U5"),
    ]
    test_scores = det.score(calibrated, test)
    te_by_id = {s.event_id: json.loads(s.reasons_json) for s in test_scores}

    assert te_by_id["te_start"]["src_dst"]["window_prior_count"] == 0
    assert te_by_id["te_start"]["src_dst"]["global_first_seen"] is True
    assert te_by_id["te_late_cal_promoted"]["src_dst"]["window_prior_count"] == 1
    assert te_by_id["te_late_cal_promoted"]["src_dst"]["global_first_seen"] is False
