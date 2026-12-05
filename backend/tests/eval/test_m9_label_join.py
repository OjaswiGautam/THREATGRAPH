from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from treatgraph.contracts.atomic import compute_sha256
from treatgraph.contracts.config import load_config
from treatgraph.contracts.schemas import get_events_arrow_schema
from treatgraph.eval.label_join import LabelJoinError, join_redteam_labels
from treatgraph.ingest.lanl_auth import ingest_lanl_auth


def _prepare_events(tmp_path: Path, lines: list[str]) -> Path:
    cfg = load_config()
    auth_file = tmp_path / "auth.txt"
    auth_file.write_text("".join(lines), encoding="utf-8")
    events_dir = tmp_path / "events"
    ingest_lanl_auth(
        auth_path=auth_file,
        events_output_dir=events_dir,
        quarantine_output_dir=tmp_path / "quarantine",
        config=cfg,
        run_id="ingest-eval-test",
    )
    return events_dir


def test_label_join_exact_duplicates_and_multi_match(tmp_path: Path):
    cfg = load_config()
    events_dir = _prepare_events(
        tmp_path,
        [
            "100,U1@DOM1,U1@DOM1,C1,C2,Kerberos,Network,LogOn,Success\n",
            "100,U1@DOM1,U1@DOM1,C1,C2,Kerberos,Network,LogOn,Fail\n",  # 2nd event matching same key
            "200,U2@DOM1,U2@DOM1,C3,C4,NTLM,Network,LogOn,Success\n",
        ],
    )
    pq_file = next(events_dir.rglob("*.parquet"))
    before_hash = compute_sha256(pq_file)

    labels_file = tmp_path / "redteam.txt"
    labels_file.write_text(
        "100,U1@DOM1,C1,C2\n"
        "100,U1@DOM1,C1,C2\n"  # exact duplicate label
        "300,U9@DOM1,C9,C10\n",  # unmatched label
        encoding="utf-8",
    )

    report_path = tmp_path / "report.json"
    res1 = join_redteam_labels(
        events_dir=events_dir,
        config=cfg,
        labels_path=labels_file,
        report_output_path=report_path,
        run_id="eval-1",
    )
    res2 = join_redteam_labels(
        events_dir=events_dir,
        config=cfg,
        labels_path=labels_file,
        run_id="eval-1",
    )

    r = res1.report
    assert r.total_label_records == 3
    assert r.unique_label_records == 2
    assert r.duplicate_label_records == 1
    assert r.matched_records == 1
    assert r.unmatched_records == 1
    assert r.match_rate == pytest.approx(0.5)
    assert r.match_rate_denominator == "unique_label_records"
    assert r.matched_event_count == 2
    assert r.duplicate_handling_summary.duplicate_key_groups == 1
    assert r.duplicate_handling_summary.multi_match_label_count == 1

    # Source event Parquet must not be modified
    assert compute_sha256(pq_file) == before_hash
    # Deterministic report
    assert res1.report.model_dump() == res2.report.model_dump()
    assert report_path.is_file()


def test_label_join_empty_label_and_empty_event_inputs(tmp_path: Path):
    cfg = load_config()
    empty_events_dir = tmp_path / "empty_events" / "source=auth" / "day=0"
    empty_events_dir.mkdir(parents=True)
    schema = get_events_arrow_schema()
    pq.write_table(
        pa.Table.from_pydict({f.name: [] for f in schema}, schema=schema),
        empty_events_dir / "part-00000.parquet",
    )

    empty_labels = tmp_path / "empty_redteam.txt"
    empty_labels.write_text("", encoding="utf-8")

    res_empty_labels = join_redteam_labels(
        events_dir=tmp_path / "empty_events",
        config=cfg,
        labels_path=empty_labels,
        run_id="eval-empty-1",
    )
    assert res_empty_labels.report.total_label_records == 0
    assert res_empty_labels.report.match_rate == 0.0

    nonempty_labels = tmp_path / "redteam.txt"
    nonempty_labels.write_text("100,U1@DOM1,C1,C2\n", encoding="utf-8")
    res_empty_events = join_redteam_labels(
        events_dir=tmp_path / "empty_events",
        config=cfg,
        labels_path=nonempty_labels,
        run_id="eval-empty-2",
    )
    assert res_empty_events.report.unique_label_records == 1
    assert res_empty_events.report.matched_records == 0
    assert res_empty_events.report.match_rate == 0.0


def test_label_join_invalid_label_format(tmp_path: Path):
    cfg = load_config()
    events_dir = _prepare_events(
        tmp_path,
        ["100,U1@DOM1,U1@DOM1,C1,C2,Kerberos,Network,LogOn,Success\n"],
    )
    bad_labels = tmp_path / "bad_redteam.txt"
    bad_labels.write_text("not_a_timestamp,U1@DOM1,C1,C2\n", encoding="utf-8")

    with pytest.raises(LabelJoinError) as exc_info:
        join_redteam_labels(
            events_dir=events_dir,
            config=cfg,
            labels_path=bad_labels,
            run_id="eval-bad",
        )
    assert exc_info.value.error_code == "INVALID_LABEL_FORMAT"


def test_label_join_verifies_all_four_dimensions_and_m2_noninterference(tmp_path: Path):
    cfg = load_config()
    events_dir = _prepare_events(
        tmp_path,
        ["100,U1@DOM1,U1@DOM1,C1,C2,Kerberos,Network,LogOn,Success\n"],
    )
    # Run M2 entity resolution into separate directory; M1 events remain joinable
    from treatgraph.entity.resolver import resolve_events_parquet

    resolve_events_parquet(
        events_input_dir=events_dir,
        events_output_dir=tmp_path / "events_resolved",
        config=cfg,
        run_id="ent-check",
    )

    labels_file = tmp_path / "redteam_dims.txt"
    labels_file.write_text(
        "100,U1@DOM1,C1,C2\n"   # exact match on all 4 dimensions
        "101,U1@DOM1,C1,C2\n"   # mismatch event_time_s
        "100,U2@DOM1,C1,C2\n"   # mismatch user_id
        "100,U1@DOM1,C9,C2\n"   # mismatch src_host_id
        "100,U1@DOM1,C1,C9\n"   # mismatch dst_host_id
        "100,u1@dom1,C1,C2\n",  # case-variant does not match raw M1 string
        encoding="utf-8",
    )
    res = join_redteam_labels(
        events_dir=events_dir,
        config=cfg,
        labels_path=labels_file,
        run_id="eval-dims",
    )
    assert res.report.unique_label_records == 6
    assert res.report.matched_records == 1
    assert res.report.unmatched_records == 5
