from __future__ import annotations

import json
import random
import subprocess
import sys
from pathlib import Path

import pyarrow.parquet as pq

from treatgraph.contracts.config import load_config
from treatgraph.contracts.schemas import get_scores_arrow_schema
from treatgraph.detect.base import EligibleEvent
from treatgraph.detect.rarity_rolling import (
    SECONDS_PER_DAY,
    RollingRarityConfig,
    RollingRarityDetector,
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


def test_rolling_window_expiration_and_inclusive_lower_boundary():
    cfg = RollingRarityConfig(window_days=7, min_lag_hours=0, first_seen_mode="window", first_seen_weight=0.6)
    det = RollingRarityDetector()
    window_s = 7 * SECONDS_PER_DAY

    # Observation at t=100
    fitted = det.fit([_ev("tr1", 100, "C1", "C2", "U1")], cfg, seed=42)
    calibrated, _ = det.calibrate(fitted, [])

    # At t = 100 + window_s (exact inclusive lower bound), t=100 is STILL in window
    # At t = 100 + window_s + 1, t=100 has EXPIRED
    events = [
        _ev("in_bound", 100 + window_s, "C1", "C2", "U1"),
        _ev("expired", 100 + window_s + 1, "C9", "C10", "U9"),
        _ev("after_expire", 100 + window_s + 2, "C1", "C2", "U1"),
    ]
    scores = {s.event_id: json.loads(s.reasons_json) for s in det.score(calibrated, events)}

    assert scores["in_bound"]["src_dst"]["window_prior_count"] == 1
    assert scores["in_bound"]["src_dst"]["window_first_seen"] is False

    # Wait: in_bound at (100 + window_s) was itself recorded, so at (100 + window_s + 2)
    # t=100 expired while in_bound remains in window! Let's verify exact count = 1 (only in_bound).
    assert scores["after_expire"]["src_dst"]["window_prior_count"] == 1
    assert scores["after_expire"]["src_dst"]["window_first_seen"] is False

    # Now test pure expiration without intermediate re-observation
    scores_pure = {
        s.event_id: json.loads(s.reasons_json)
        for s in det.score(calibrated, [_ev("only_expired", 100 + window_s + 1, "C1", "C2", "U1")])
    }
    assert scores_pure["only_expired"]["src_dst"]["window_prior_count"] == 0
    assert scores_pure["only_expired"]["src_dst"]["window_first_seen"] is True
    assert scores_pure["only_expired"]["src_dst"]["global_first_seen"] is False


def test_first_seen_modes_window_vs_global_and_null_user():
    window_s = 7 * SECONDS_PER_DAY
    ev_train = [_ev("tr1", 10, "C1", "C2", "U1")]
    ev_dormant = [_ev("reemerge", 10 + window_s + 100, "C1", "C2", "U1")]
    ev_null_user = [_ev("null_u", 10 + window_s + 100, "C3", "C4", None)]

    det = RollingRarityDetector()
    cfg_win = RollingRarityConfig(window_days=7, first_seen_mode="window", first_seen_weight=0.6)
    cfg_glob = RollingRarityConfig(window_days=7, first_seen_mode="global", first_seen_weight=0.6)

    art_win = det.fit(ev_train, cfg_win, seed=42)
    art_glob = det.fit(ev_train, cfg_glob, seed=42)

    s_win = det.score(art_win, [*ev_dormant, *ev_null_user])
    s_glob = det.score(art_glob, [*ev_dormant, *ev_null_user])

    # Dormant pair gets first-seen boost under "window" mode, not under "global" mode
    by_id_win = {s.event_id: s for s in s_win}
    by_id_glob = {s.event_id: s for s in s_glob}
    assert by_id_win["reemerge"].raw_score > by_id_glob["reemerge"].raw_score
    assert json.loads(by_id_win["null_u"].reasons_json)["user_dst"]["present"] is False


def test_min_lag_hours_delays_observation_entry():
    cfg = RollingRarityConfig(window_days=7, min_lag_hours=24, first_seen_mode="window")
    det = RollingRarityDetector()
    fitted = det.fit([_ev("tr1", 100, "C1", "C2", "U1")], cfg, seed=42)

    # At t = 100 + 3600 (1h later < 24h lag), tr1 is still in lag buffer and not in window
    # At t = 100 + 24*3600 + 1 (> 24h lag), tr1 enters the active window
    events = [
        _ev("too_recent", 100 + 3600, "C1", "C2", "U1"),
        _ev("lag_elapsed", 100 + 24 * 3600 + 1, "C1", "C2", "U1"),
    ]
    reasons = {s.event_id: json.loads(s.reasons_json) for s in det.score(fitted, events)}
    assert reasons["too_recent"]["src_dst"]["window_prior_count"] == 0
    assert reasons["lag_elapsed"]["src_dst"]["window_prior_count"] == 1


def test_temporal_same_second_isolation_order_independence_and_immutability():
    cfg = RollingRarityConfig(window_days=7, min_lag_hours=0, first_seen_mode="window", first_seen_weight=0.6)
    det = RollingRarityDetector()
    fitted = det.fit([_ev("tr1", 10, "C1", "C2", "U1")], cfg, seed=42)
    calibrated, _ = det.calibrate(fitted, [_ev("cal1", 604800, "C1", "C2", "U1")])
    frozen_calib = calibrated.calibration
    snapshot_before = calibrated.snapshot

    events = [
        _ev("t1_a", 1209600, "C1", "C2", "U1"),
        _ev("t1_b", 1209600, "C1", "C2", "U1"),
        _ev("t1_c", 1209600, "C8", "C9", "U8"),
        _ev("t2_a", 1209605, "C8", "C9", "U8"),
    ]
    s_fwd = det.score(calibrated, events)
    shuffled = list(events)
    random.Random(123).shuffle(shuffled)
    s_shuf = det.score(calibrated, shuffled)

    assert s_fwd == s_shuf
    assert calibrated.calibration == frozen_calib
    assert calibrated.snapshot == snapshot_before

    by_id = {s.event_id: s for s in s_fwd}
    assert by_id["t1_a"].raw_score == by_id["t1_b"].raw_score
    assert by_id["t1_c"].raw_score > by_id["t2_a"].raw_score


def test_cli_rolling_mode_end_to_end_and_determinism(tmp_path: Path):
    backend_dir = Path(__file__).resolve().parents[2]
    cfg = load_config()
    auth_file = tmp_path / "auth.txt"
    auth_file.write_text(
        "10,U1@DOM1,U1@DOM1,C1,C2,Kerberos,Network,LogOn,Success\n"
        "604800,U1@DOM1,U1@DOM1,C1,C2,Kerberos,Network,LogOn,Success\n"
        "1209600,U1@DOM1,U1@DOM1,C1,C2,NTLM,Network,LogOn,Fail\n",
        encoding="utf-8",
    )
    events_dir = tmp_path / "events"
    ingest_lanl_auth(
        auth_path=auth_file,
        events_output_dir=events_dir,
        quarantine_output_dir=tmp_path / "quarantine",
        config=cfg,
        run_id="ing-roll",
    )

    for run_idx in (1, 2):
        proc = subprocess.run(
            [
                sys.executable,
                str(backend_dir / "scripts" / "run_stage.py"),
                "rarity-baseline",
                "--detector-mode",
                "rolling",
                "--events-dir",
                str(events_dir),
                "--output-dir",
                str(tmp_path / f"scores_{run_idx}"),
                "--report-dir",
                str(tmp_path / f"reports_{run_idx}"),
                "--run-id",
                "cli-roll-1",
            ],
            cwd=backend_dir,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr

    pf1 = pq.ParquetFile(tmp_path / "scores_1" / "scores.parquet")
    pf2 = pq.ParquetFile(tmp_path / "scores_2" / "scores.parquet")
    assert pf1.schema_arrow.equals(get_scores_arrow_schema())
    assert pf1.read().to_pydict() == pf2.read().to_pydict()
