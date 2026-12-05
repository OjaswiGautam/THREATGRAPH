from __future__ import annotations

import json
import logging
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from treatgraph.contracts.atomic import compute_sha256
from treatgraph.contracts.config import load_config
from treatgraph.contracts.logging import get_logger
from treatgraph.contracts.manifest import StageManifest
from treatgraph.contracts.schemas import get_events_arrow_schema
from treatgraph.ingest.lanl_auth import ingest_lanl_auth, parse_auth_line
from treatgraph.ingest.quarantine import (
    INVALID_DATA_TYPE,
    INVALID_FIELD_COUNT,
    INVALID_RECORD_STRUCTURE,
    INVALID_REQUIRED_FIELD,
    INVALID_TIMESTAMP,
    QuarantineThresholdExceededError,
)


def _make_valid_line(time_s: int = 1, user: str = "U1@DOM1", src: str = "C1", dst: str = "C2") -> str:
    return f"{time_s},{user},{user},{src},{dst},Kerberos,Network,LogOn,Success\n"


def test_parse_valid_and_nullable_question_marks():
    rec, err = parse_auth_line(
        "42,U10@DOM1,?,C10,?,?,Network,?,Fail\n",
        line_no=7,
        dataset_name="lanl_cyber1",
    )
    assert err is None
    assert rec is not None
    assert rec["event_id"] == "lanl_cyber1:auth:7"
    assert rec["source"] == "auth"
    assert rec["event_time_s"] == 42
    assert rec["src_host_id"] == "C10"
    assert rec["dst_host_id"] is None
    assert rec["user_id"] == "U10@DOM1"
    assert rec["dst_user_id"] is None
    assert rec["auth_type"] is None
    assert rec["logon_type"] == "Network"
    assert rec["orientation"] is None
    assert rec["success"] is False


def test_parse_error_classifications():
    assert parse_auth_line("1,U1,U2,C1,C2,Kerb,Net,LogOn", 1, "ds")[1] == INVALID_FIELD_COUNT
    assert parse_auth_line("abc,U1,U2,C1,C2,Kerb,Net,LogOn,Success", 2, "ds")[1] == INVALID_TIMESTAMP
    assert parse_auth_line("0,U1,U2,C1,C2,Kerb,Net,LogOn,Success", 3, "ds")[1] == INVALID_TIMESTAMP
    assert parse_auth_line("5,U1,U2,?,C2,Kerb,Net,LogOn,Success", 4, "ds")[1] == INVALID_REQUIRED_FIELD
    assert parse_auth_line("5,U1,U2,C1,C2,Kerb,Net,LogOn,Maybe", 5, "ds")[1] == INVALID_DATA_TYPE
    assert parse_auth_line("   \n", 6, "ds")[1] == INVALID_RECORD_STRUCTURE


def test_ingest_streaming_partitions_manifest_and_determinism(tmp_path: Path):
    cfg = load_config()
    auth_file = tmp_path / "auth.txt"
    lines = [
        _make_valid_line(1, "U1@DOM1", "C1", "C2"),
        "bad,line,only,4,fields\n",
        _make_valid_line(86400, "U2@DOM1", "C3", "C4"),  # day 1
        _make_valid_line(86401, "U3@DOM1", "C5", "C6"),  # day 1
    ]
    # Add enough valid rows so 1 bad row is < 0.1% (1 / 1004 < 0.001)
    lines.extend(_make_valid_line(2 + i, "U1@DOM1", "C1", "C2") for i in range(1000))
    auth_file.write_text("".join(lines), encoding="utf-8")

    events_out_1 = tmp_path / "events_1"
    quarantine_out_1 = tmp_path / "quarantine_1"
    res1 = ingest_lanl_auth(
        auth_path=auth_file,
        events_output_dir=events_out_1,
        quarantine_output_dir=quarantine_out_1,
        config=cfg,
        run_id="run-det-1",
        batch_size=200,
    )

    assert res1.total_rows == 1004
    assert res1.valid_rows == 1003
    assert res1.rejected_rows == 1
    assert res1.malformed_rate < 0.001

    # Check partitions (day=0 and day=1) and schema
    day0_parts = sorted((events_out_1 / "source=auth" / "day=0").glob("*.parquet"))
    day1_parts = sorted((events_out_1 / "source=auth" / "day=1").glob("*.parquet"))
    assert len(day0_parts) >= 2  # bounded batch_size=200 forced multiple parts
    assert len(day1_parts) >= 1

    expected_schema = get_events_arrow_schema()
    for part in [*day0_parts, *day1_parts]:
        pf = pq.ParquetFile(part)
        assert pf.schema_arrow.equals(expected_schema)

    # Check manifest & SHA-256
    manifest = StageManifest.model_validate_json(
        (events_out_1 / "manifest.json").read_text(encoding="utf-8")
    )
    assert manifest.run_id == "run-det-1"
    assert manifest.stage == "ingest"
    assert sum(f.row_count for f in manifest.files) == 1003
    for mf in manifest.files:
        assert compute_sha256(events_out_1 / mf.path) == mf.sha256

    # Check quarantine content
    q_parts = list(quarantine_out_1.glob("*.parquet"))
    assert len(q_parts) == 1
    q_table = pq.read_table(q_parts[0]).to_pydict()
    assert q_table["line_no"] == [2]
    assert q_table["raw_line"] == ["bad,line,only,4,fields"]
    assert q_table["error_code"] == [INVALID_FIELD_COUNT]

    # Repeat run determinism
    events_out_2 = tmp_path / "events_2"
    quarantine_out_2 = tmp_path / "quarantine_2"
    res2 = ingest_lanl_auth(
        auth_path=auth_file,
        events_output_dir=events_out_2,
        quarantine_output_dir=quarantine_out_2,
        config=cfg,
        run_id="run-det-1",
        batch_size=200,
    )
    assert [f.sha256 for f in res1.manifest.files] == [f.sha256 for f in res2.manifest.files]
    assert [f.row_count for f in res1.manifest.files] == [f.row_count for f in res2.manifest.files]


def test_quarantine_threshold_exact_boundary_and_above(tmp_path: Path):
    cfg = load_config()
    # Exactly 0.1%: 1 bad row out of 1000 total rows -> allowed
    exact_file = tmp_path / "exact.txt"
    exact_lines = [_make_valid_line(i + 1) for i in range(999)] + ["bad_row\n"]
    exact_file.write_text("".join(exact_lines), encoding="utf-8")

    res_exact = ingest_lanl_auth(
        auth_path=exact_file,
        events_output_dir=tmp_path / "events_exact",
        quarantine_output_dir=tmp_path / "q_exact",
        config=cfg,
        run_id="run-exact",
    )
    assert res_exact.rejected_rows == 1
    assert res_exact.malformed_rate == pytest.approx(0.001)

    # Above 0.1%: 2 bad rows out of 1000 -> fails and preserves existing output
    existing_out = tmp_path / "events_existing"
    existing_out.mkdir()
    sentinel = existing_out / "sentinel.txt"
    sentinel.write_text("keep-me", encoding="utf-8")

    above_file = tmp_path / "above.txt"
    above_lines = [_make_valid_line(i + 1) for i in range(998)] + ["bad1\n", "bad2\n"]
    above_file.write_text("".join(above_lines), encoding="utf-8")

    with pytest.raises(QuarantineThresholdExceededError):
        ingest_lanl_auth(
            auth_path=above_file,
            events_output_dir=existing_out,
            quarantine_output_dir=tmp_path / "q_above",
            config=cfg,
            run_id="run-above",
        )
    assert sentinel.read_text(encoding="utf-8") == "keep-me"
    assert not (tmp_path / "q_above").exists()


def test_logs_never_contain_raw_event_lines(tmp_path: Path, capsys):
    cfg = load_config()
    auth_file = tmp_path / "auth.txt"
    secret_marker = "SECRET_RAW_HOST_TOKEN_XYZ"
    auth_file.write_text(
        f"1,U1@DOM1,U2@DOM1,{secret_marker},C2,Kerb,Net,LogOn,Success\n"
        f"bad,{secret_marker}\n",
        encoding="utf-8",
    )
    import io

    stream = io.StringIO()
    logger = get_logger("test.ingest.noleak", stream=stream, level=logging.INFO)
    with pytest.raises(QuarantineThresholdExceededError):
        ingest_lanl_auth(
            auth_path=auth_file,
            events_output_dir=tmp_path / "ev",
            quarantine_output_dir=tmp_path / "q",
            config=cfg,
            run_id="run-log",
            logger=logger,
        )
    log_text = stream.getvalue()
    assert secret_marker not in log_text
    for line in log_text.strip().splitlines():
        parsed = json.loads(line)
        assert parsed["stage"] == "ingest"
        assert parsed["run_id"] == "run-log"


def test_ingest_zero_records_and_no_duplicate_quarantine_counting(tmp_path: Path):
    cfg = load_config()
    empty_file = tmp_path / "empty_auth.txt"
    empty_file.write_text("", encoding="utf-8")

    res_empty = ingest_lanl_auth(
        auth_path=empty_file,
        events_output_dir=tmp_path / "ev_empty",
        quarantine_output_dir=tmp_path / "q_empty",
        config=cfg,
        run_id="run-empty",
    )
    assert res_empty.total_rows == 0
    assert res_empty.valid_rows == 0
    assert res_empty.rejected_rows == 0
    assert res_empty.malformed_rate == 0.0

    # Multiple distinct malformed rows are each counted once
    mixed_file = tmp_path / "mixed.txt"
    mixed_lines = [_make_valid_line(i + 1) for i in range(3000)] + [
        "bad_fields\n",
        "not_int,U1,U2,C1,C2,Kerb,Net,LogOn,Success\n",
        "10,U1,U2,?,C2,Kerb,Net,LogOn,Success\n",
    ]
    mixed_file.write_text("".join(mixed_lines), encoding="utf-8")
    res_mixed = ingest_lanl_auth(
        auth_path=mixed_file,
        events_output_dir=tmp_path / "ev_mixed",
        quarantine_output_dir=tmp_path / "q_mixed",
        config=cfg,
        run_id="run-mixed",
    )
    assert res_mixed.rejected_rows == 3
    q_table = pq.read_table(next((tmp_path / "q_mixed").glob("*.parquet"))).to_pydict()
    assert len(q_table["line_no"]) == 3
    assert len(set(q_table["line_no"])) == 3


def test_atomic_publication_failure_recovery(tmp_path: Path, monkeypatch):
    cfg = load_config()
    auth_file = tmp_path / "auth.txt"
    auth_file.write_text(_make_valid_line(1), encoding="utf-8")

    events_out = tmp_path / "events_target"
    quarantine_out = tmp_path / "q_target"
    ingest_lanl_auth(
        auth_path=auth_file,
        events_output_dir=events_out,
        quarantine_output_dir=quarantine_out,
        config=cfg,
        run_id="run-initial",
    )
    initial_manifest = (events_out / "manifest.json").read_text(encoding="utf-8")

    # 1. Parquet write failure preserves existing output and cleans staging
    def _fail_write(*args, **kwargs):
        raise OSError("simulated disk full during parquet write")

    monkeypatch.setattr("treatgraph.ingest.lanl_auth.pq.write_table", _fail_write)
    with pytest.raises(OSError, match="simulated disk full"):
        ingest_lanl_auth(
            auth_path=auth_file,
            events_output_dir=events_out,
            quarantine_output_dir=tmp_path / "q_fail_1",
            config=cfg,
            run_id="run-fail-pq",
        )
    monkeypatch.undo()
    assert (events_out / "manifest.json").read_text(encoding="utf-8") == initial_manifest
    assert not list(tmp_path.glob(".staging_*"))

    # 2. Manifest generation failure preserves existing output and cleans staging
    def _fail_manifest(*args, **kwargs):
        raise RuntimeError("simulated manifest failure")

    monkeypatch.setattr("treatgraph.ingest.lanl_auth.build_stage_manifest", _fail_manifest)
    with pytest.raises(RuntimeError, match="simulated manifest failure"):
        ingest_lanl_auth(
            auth_path=auth_file,
            events_output_dir=events_out,
            quarantine_output_dir=tmp_path / "q_fail_2",
            config=cfg,
            run_id="run-fail-manifest",
        )
    monkeypatch.undo()
    assert (events_out / "manifest.json").read_text(encoding="utf-8") == initial_manifest
    assert not list(tmp_path.glob(".staging_*"))

    # 3. Final directory swap failure restores backup_dir to target_dir
    orig_replace = Path.replace

    def _fail_staging_swap(self: Path, target: Path) -> Path:
        if self.name.startswith(".staging_") and target == events_out:
            raise OSError("simulated rename failure")
        return orig_replace(self, target)

    monkeypatch.setattr(Path, "replace", _fail_staging_swap)
    with pytest.raises(Exception, match="Failed atomic publish"):
        ingest_lanl_auth(
            auth_path=auth_file,
            events_output_dir=events_out,
            quarantine_output_dir=tmp_path / "q_fail_3",
            config=cfg,
            run_id="run-fail-swap",
        )
    monkeypatch.undo()
    assert (events_out / "manifest.json").read_text(encoding="utf-8") == initial_manifest
    assert not list(tmp_path.glob(".staging_*"))
    assert not list(tmp_path.glob(".backup_*"))
