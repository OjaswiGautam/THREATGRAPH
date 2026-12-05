from __future__ import annotations

import json
import math
import random
import subprocess
import sys
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from treatgraph.contracts.atomic import compute_sha256
from treatgraph.contracts.config import load_config
from treatgraph.contracts.manifest import StageManifest
from treatgraph.contracts.schemas import get_scores_arrow_schema
from treatgraph.detect.base import EligibleEvent, filter_eligible_events
from treatgraph.detect.baseline_io import (
    build_daily_volume_report,
    run_rarity_baseline_pipeline,
    write_scores_atomic,
)
from treatgraph.detect.rarity import RarityDetector, load_rarity_config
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


def test_eligibility_filtering():
    rows = [
        {"event_id": "e1", "source": "auth", "event_time_s": 10, "src_host_id": "C1", "dst_host_id": "C2", "user_id": "U1"},
        {"event_id": "e2", "source": "auth", "event_time_s": 11, "src_host_id": "C1", "dst_host_id": "C1", "user_id": "U1"},  # local
        {"event_id": "e3", "source": "proc", "event_time_s": 12, "src_host_id": "C1", "dst_host_id": "C2", "user_id": "U1"},  # non-auth
        {"event_id": "e4", "source": "auth", "event_time_s": 13, "src_host_id": "C1", "dst_host_id": None, "user_id": "U1"},  # missing dst
        {"event_id": "e5", "source": "auth", "event_time_s": 14, "src_host_id": None, "dst_host_id": "C2", "user_id": "U1"},  # missing src
        {"event_id": "e6", "source": "auth", "event_time_s": 15, "src_host_id": "C3", "dst_host_id": "C4", "user_id": None},  # null user ok
    ]
    eligible = filter_eligible_events(rows)
    assert [ev.event_id for ev in eligible] == ["e1", "e6"]
    assert eligible[0].event_time_s == 10
    assert eligible[1].user_id is None


def test_same_second_tie_handling_and_order_independence():
    rcfg = load_rarity_config()
    det = RarityDetector()
    fitted = det.fit([_ev("tr1", 10, "C1", "C2", "U1")], rcfg, seed=42)
    calibrated, _ = det.calibrate(fitted, [_ev("cal1", 100, "C1", "C2", "U1")])

    # Two identical-pair events + one unseen-pair event at the exact same second t=200
    group = [
        _ev("t200_a", 200, "C1", "C2", "U1"),
        _ev("t200_b", 200, "C1", "C2", "U1"),
        _ev("t200_c", 200, "C9", "C10", "U9"),
        _ev("t201_a", 201, "C9", "C10", "U9"),  # later second sees t=200 updates
    ]
    scores_fwd = det.score(calibrated, group)

    shuffled = list(group)
    random.Random(7).shuffle(shuffled)
    scores_shuf = det.score(calibrated, shuffled)

    assert scores_fwd == scores_shuf
    by_id = {s.event_id: s for s in scores_fwd}
    # Same-second identical pairs see identical pre-group state
    assert by_id["t200_a"].raw_score == by_id["t200_b"].raw_score
    assert by_id["t200_a"].reasons_json == by_id["t200_b"].reasons_json
    # Unseen pair at t=200 has higher raw_score than at t=201 (after t=200 group update)
    assert by_id["t200_c"].raw_score > by_id["t201_a"].raw_score


def test_strict_historical_semantics_and_split_isolation():
    rcfg = load_rarity_config()
    det = RarityDetector()

    train = [_ev("tr1", 10, "C1", "C2", "U1"), _ev("tr2", 20, "C1", "C2", "U1")]
    calib = [_ev("c1", 604800, "C1", "C2", "U1"), _ev("c2", 604801, "C3", "C4", "U2")]
    test_a = [_ev("te1", 1209600, "C1", "C2", "U1")]
    test_b = [_ev("te1", 1209600, "C1", "C2", "U1"), _ev("te2", 1209700, "C5", "C6", "U3")]

    fitted = det.fit(train, rcfg, seed=42)
    calibrated, calib_scores = det.calibrate(fitted, calib)
    frozen_calib_copy = calibrated.calibration

    # Scoring test_a vs test_b does not mutate calibrated artifact or affect te1
    s_a = det.score(calibrated, test_a)
    s_b = det.score(calibrated, test_b)
    assert calibrated.calibration == frozen_calib_copy
    assert s_a[0] == s_b[0]
    assert len(calib_scores) == 2


def test_determinism_schema_manifest_and_volume_report(tmp_path: Path):
    cfg = load_config()
    rcfg = load_rarity_config()
    auth_file = tmp_path / "auth.txt"
    lines = [
        # Training (< 604800)
        "10,U1@DOM1,U1@DOM1,C1,C2,Kerberos,Network,LogOn,Success\n",
        "20,U1@DOM1,U1@DOM1,C1,C1,Kerberos,Interactive,LogOn,Success\n",  # local excluded
        # Calibration [604800, 1209600) -> day 7
        "604800,U1@DOM1,U1@DOM1,C1,C2,Kerberos,Network,LogOn,Success\n",
        "604805,U2@DOM1,U2@DOM1,C3,C4,NTLM,Network,LogOn,Fail\n",
        "604810,?,?,C5,C6,NTLM,Network,LogOn,Success\n",  # null user
        # Test (>= 1209600) -> day 14
        "1209600,U1@DOM1,U1@DOM1,C1,C2,Kerberos,Network,LogOn,Success\n",
        "1209605,U9@DOM1,U9@DOM1,C9,C10,NTLM,Network,LogOn,Fail\n",
    ]
    auth_file.write_text("".join(lines), encoding="utf-8")

    events_dir = tmp_path / "events"
    ingest_lanl_auth(
        auth_path=auth_file,
        events_output_dir=events_dir,
        quarantine_output_dir=tmp_path / "quarantine",
        config=cfg,
        run_id="ing-1",
    )

    res1 = run_rarity_baseline_pipeline(
        events_dir=events_dir,
        scores_output_dir=tmp_path / "scores_1",
        report_dir=tmp_path / "reports_1",
        config=cfg,
        rarity_config=rcfg,
        run_id="base-1",
        seed=42,
    )
    res2 = run_rarity_baseline_pipeline(
        events_dir=events_dir,
        scores_output_dir=tmp_path / "scores_2",
        report_dir=tmp_path / "reports_2",
        config=cfg,
        rarity_config=rcfg,
        run_id="base-1",
        seed=42,
    )

    # Schema validation
    pq1 = tmp_path / "scores_1" / "scores.parquet"
    pq2 = tmp_path / "scores_2" / "scores.parquet"
    pf1 = pq.ParquetFile(pq1)
    assert pf1.schema_arrow.equals(get_scores_arrow_schema())
    t1 = pf1.read().to_pydict()
    t2 = pq.ParquetFile(pq2).read().to_pydict()
    assert t1 == t2
    assert len(t1["event_id"]) == 5  # 3 calibration + 2 test eligible events
    for p, raw, z in zip(t1["percentile"], t1["raw_score"], t1["z_score"], strict=True):
        assert 0.0 <= p <= 1.0
        assert math.isfinite(raw) and math.isfinite(z)
    for rj in t1["reasons_json"]:
        parsed = json.loads(rj)
        assert parsed["detector"] == "rarity"

    # Manifest integrity
    manifest = StageManifest.model_validate_json(
        (tmp_path / "scores_1" / "manifest.json").read_text(encoding="utf-8")
    )
    assert manifest.stage == "score"
    assert manifest.files[0].row_count == 5
    assert manifest.files[0].sha256 == compute_sha256(pq1)
    assert res1.manifest.files[0].sha256 == res2.manifest.files[0].sha256

    # Daily volume report
    vol = json.loads((tmp_path / "reports_1" / "daily_volume_report.json").read_text(encoding="utf-8"))
    assert vol["day_definition"] == "event_time_s // 86400"
    assert (tmp_path / "reports_1" / "daily_volume_report.md").is_file()
    counts_by_day = {d["day_index"]: d for d in vol["daily_event_counts"]}
    assert counts_by_day[0]["total_auth_events"] == 2
    assert counts_by_day[0]["eligible_remote_auth_events"] == 1
    assert counts_by_day[7]["eligible_remote_auth_events"] == 3
    assert counts_by_day[14]["eligible_remote_auth_events"] == 2


def test_failed_score_write_does_not_publish_partial_output(tmp_path: Path, monkeypatch):
    cfg = load_config()
    out_dir = tmp_path / "scores_existing"
    out_dir.mkdir()
    sentinel = out_dir / "keep.txt"
    sentinel.write_text("intact", encoding="utf-8")

    def _boom(*args, **kwargs):
        raise OSError("disk error")

    monkeypatch.setattr("treatgraph.detect.baseline_io.pq.write_table", _boom)
    with pytest.raises(OSError, match="disk error"):
        write_scores_atomic(
            scores=[],
            output_dir=out_dir,
            run_id="r-fail",
            inputs=[],
            config=cfg,
            seed=42,
        )
    assert sentinel.read_text(encoding="utf-8") == "intact"
    assert not list(tmp_path.glob(".staging_*"))


def test_daily_volume_report_calculations():
    rcfg = load_rarity_config()
    det = RarityDetector()
    fitted = det.fit([], rcfg, seed=42)
    _, calib_scores = det.calibrate(fitted, [_ev("c1", 604800, "C1", "C2", "U1")])
    report = build_daily_volume_report(
        run_id="vol-1",
        dataset="lanl_cyber1",
        total_auth_by_day={7: 2},
        eligible_by_day={7: 1},
        calibration_scores=calib_scores,
        test_scores=[],
        thresholds=(0.990, 0.999),
    )
    assert report["calibration_estimates"]["aggregate_totals"]["0.9900"]["estimated_alerts"] == 1
    assert report["calibration_estimates"]["aggregate_totals"]["0.9900"]["alert_rate"] == 1.0


def test_cli_rarity_baseline_end_to_end(tmp_path: Path):
    backend_dir = Path(__file__).resolve().parents[2]
    cfg = load_config()
    auth_file = tmp_path / "auth.txt"
    auth_file.write_text(
        "10,U1@DOM1,U1@DOM1,C1,C2,Kerberos,Network,LogOn,Success\n"
        "604800,U1@DOM1,U1@DOM1,C1,C2,Kerberos,Network,LogOn,Success\n"
        "1209600,U2@DOM1,U2@DOM1,C3,C4,NTLM,Network,LogOn,Fail\n",
        encoding="utf-8",
    )
    events_dir = tmp_path / "events"
    ingest_lanl_auth(
        auth_path=auth_file,
        events_output_dir=events_dir,
        quarantine_output_dir=tmp_path / "quarantine",
        config=cfg,
        run_id="ing-cli",
    )

    scores_dir = tmp_path / "scores"
    report_dir = tmp_path / "reports"
    proc = subprocess.run(
        [
            sys.executable,
            str(backend_dir / "scripts" / "run_stage.py"),
            "rarity-baseline",
            "--events-dir",
            str(events_dir),
            "--output-dir",
            str(scores_dir),
            "--report-dir",
            str(report_dir),
            "--run-id",
            "cli-base-1",
        ],
        cwd=backend_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["stage"] == "rarity-baseline"
    assert payload["calibration_count"] == 1
    assert payload["test_count"] == 1
    assert (scores_dir / "scores.parquet").is_file()
    assert (scores_dir / "manifest.json").is_file()
    assert (report_dir / "daily_volume_report.json").is_file()
