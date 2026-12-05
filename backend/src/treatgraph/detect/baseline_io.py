"""Offline Parquet I/O, atomic score/manifest publication, and daily alert-volume reporting."""

from __future__ import annotations

import json
import logging
import shutil
import time
import uuid
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from treatgraph.contracts.atomic import (
    build_stage_manifest,
    create_staging_dir,
    publish_staging_dir,
)
from treatgraph.contracts.config import (
    PipelineConfig,
    compute_config_hash,
    generate_run_id,
    get_code_version,
)
from treatgraph.contracts.logging import get_logger, log_stage_event
from treatgraph.contracts.manifest import StageManifest
from treatgraph.contracts.schemas import (
    get_events_arrow_schema,
    get_scores_arrow_schema,
    get_scores_schema_version,
    validate_parquet_file,
)
from treatgraph.detect.base import EligibleEvent, ScoreRecord, filter_eligible_events
from treatgraph.detect.rarity import RarityConfig, RarityDetector
from treatgraph.detect.rarity_rolling import RollingRarityConfig, RollingRarityDetector

SECONDS_PER_DAY = 86_400
DEFAULT_VOLUME_THRESHOLDS: tuple[float, ...] = (0.990, 0.995, 0.999, 0.9995)


class BaselineExecutionError(RuntimeError):
    """Raised when Phase 0 baseline loading, scoring, or publication fails."""

    def __init__(self, message: str, error_code: str = "BASELINE_FAILED") -> None:
        super().__init__(message)
        self.error_code = error_code


@dataclass(frozen=True)
class LoadedEventsSummary:
    eligible_events: list[EligibleEvent]
    total_auth_by_day: dict[int, int]
    eligible_by_day: dict[int, int]
    input_sources: list[str]


@dataclass(frozen=True)
class BaselineRunResult:
    run_id: str
    scores_dir: Path
    report_dir: Path
    manifest: StageManifest
    calibration_count: int
    test_count: int


def load_eligible_auth_events(
    events_dir: Path,
    *,
    batch_size: int = 50_000,
) -> LoadedEventsSummary:
    """Stream normalized Parquet events, validate schema, and filter eligible remote-auth."""
    if not events_dir.is_dir():
        raise BaselineExecutionError(
            f"Normalized events directory not found: {events_dir}",
            error_code="INPUT_INTEGRITY",
        )
    parquet_files = sorted(events_dir.rglob("*.parquet"))
    if not parquet_files:
        raise BaselineExecutionError(
            f"No Parquet event files found in {events_dir}",
            error_code="INPUT_INTEGRITY",
        )

    events_schema = get_events_arrow_schema()
    eligible_events: list[EligibleEvent] = []
    total_auth_by_day: Counter[int] = Counter()
    eligible_by_day: Counter[int] = Counter()

    for pq_file in parquet_files:
        validate_parquet_file(pq_file, events_schema)
        pf = pq.ParquetFile(pq_file)
        for batch in pf.iter_batches(
            batch_size=batch_size,
            columns=["event_id", "source", "event_time_s", "src_host_id", "dst_host_id", "user_id"],
        ):
            data = batch.to_pydict()
            n_rows = batch.num_rows
            rows = [
                {
                    "event_id": data["event_id"][i],
                    "source": data["source"][i],
                    "event_time_s": data["event_time_s"][i],
                    "src_host_id": data["src_host_id"][i],
                    "dst_host_id": data["dst_host_id"][i],
                    "user_id": data["user_id"][i],
                }
                for i in range(n_rows)
            ]
            for row in rows:
                if row["source"] == "auth":
                    day = int(row["event_time_s"]) // SECONDS_PER_DAY
                    total_auth_by_day[day] += 1
            batch_eligible = filter_eligible_events(rows)
            for ev in batch_eligible:
                day = ev.event_time_s // SECONDS_PER_DAY
                eligible_by_day[day] += 1
            eligible_events.extend(batch_eligible)

    manifest_path = events_dir / "manifest.json"
    inputs = [manifest_path.as_posix()] if manifest_path.is_file() else [events_dir.as_posix()]
    return LoadedEventsSummary(
        eligible_events=eligible_events,
        total_auth_by_day=dict(total_auth_by_day),
        eligible_by_day=dict(eligible_by_day),
        input_sources=inputs,
    )


def write_scores_atomic(
    *,
    scores: Sequence[ScoreRecord],
    output_dir: Path,
    run_id: str,
    inputs: list[str],
    config: PipelineConfig,
    seed: int,
) -> StageManifest:
    """Write score records to Parquet matching scores.schema.json and publish atomically."""
    scores_schema = get_scores_arrow_schema()
    schema_version = get_scores_schema_version()
    config_hash = compute_config_hash(config)
    code_version = get_code_version()

    staging_dir = create_staging_dir(output_dir)
    try:
        table = pa.Table.from_pydict(
            {
                "event_id": [s.event_id for s in scores],
                "event_time_s": [s.event_time_s for s in scores],
                "raw_score": [s.raw_score for s in scores],
                "z_score": [s.z_score for s in scores],
                "percentile": [s.percentile for s in scores],
                "reasons_json": [s.reasons_json for s in scores],
            },
            schema=scores_schema,
        )
        pq.write_table(table, staging_dir / "scores.parquet")

        manifest = build_stage_manifest(
            staging_dir=staging_dir,
            run_id=run_id,
            stage="score",
            schema_version=schema_version,
            inputs=inputs,
            config_hash=config_hash,
            code_version=code_version,
            seed=seed,
            expected_schema=scores_schema,
        )
        (staging_dir / "manifest.json").write_text(
            manifest.model_dump_json(indent=2),
            encoding="utf-8",
        )
        publish_staging_dir(staging_dir, output_dir)
        return manifest
    except Exception:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        raise


def build_daily_volume_report(
    *,
    run_id: str,
    dataset: str,
    total_auth_by_day: dict[int, int],
    eligible_by_day: dict[int, int],
    calibration_scores: Sequence[ScoreRecord],
    test_scores: Sequence[ScoreRecord],
    thresholds: Sequence[float] = DEFAULT_VOLUME_THRESHOLDS,
) -> dict[str, Any]:
    """Compute deterministic daily event counts and alert-volume estimates per threshold."""
    all_days = sorted(set(total_auth_by_day.keys()) | set(eligible_by_day.keys()))
    daily_event_counts = [
        {
            "day_index": day,
            "total_auth_events": total_auth_by_day.get(day, 0),
            "eligible_remote_auth_events": eligible_by_day.get(day, 0),
        }
        for day in all_days
    ]

    def _estimate_window(window_name: str, window_scores: Sequence[ScoreRecord]) -> dict[str, Any]:
        by_day: dict[int, list[ScoreRecord]] = defaultdict(list)
        for rec in window_scores:
            by_day[rec.event_time_s // SECONDS_PER_DAY].append(rec)

        rows: list[dict[str, Any]] = []
        totals: dict[str, dict[str, Any]] = {}
        for thresh in thresholds:
            thresh_key = f"{thresh:.4f}"
            total_eligible = len(window_scores)
            total_alerts = sum(1 for rec in window_scores if rec.percentile >= thresh)
            totals[thresh_key] = {
                "candidate_threshold": thresh,
                "eligible_events": total_eligible,
                "estimated_alerts": total_alerts,
                "alert_rate": round(total_alerts / total_eligible, 6) if total_eligible > 0 else 0.0,
            }
            for day in sorted(by_day.keys()):
                day_recs = by_day[day]
                n_elig = len(day_recs)
                n_alerts = sum(1 for rec in day_recs if rec.percentile >= thresh)
                rows.append(
                    {
                        "day_index": day,
                        "eligible_events": n_elig,
                        "candidate_threshold": thresh,
                        "estimated_alerts": n_alerts,
                        "alert_rate": round(n_alerts / n_elig, 6) if n_elig > 0 else 0.0,
                    }
                )
        return {
            "window": window_name,
            "daily_estimates": rows,
            "aggregate_totals": totals,
        }

    return {
        "run_id": run_id,
        "dataset": dataset,
        "day_definition": "event_time_s // 86400",
        "threshold_assumptions": [
            "Percentiles are computed strictly against the frozen calibration-window raw_score distribution.",
            "Events with percentile >= candidate_threshold are counted as estimated alerts.",
            "No red-team labels were read or used to select or tune candidate thresholds.",
        ],
        "daily_event_counts": daily_event_counts,
        "calibration_estimates": _estimate_window("calibration", calibration_scores),
        "test_projections": _estimate_window("test", test_scores),
    }


def write_daily_volume_report_atomic(report: dict[str, Any], report_dir: Path) -> tuple[Path, Path]:
    """Atomically write daily_volume_report.json and daily_volume_report.md."""
    report_dir.mkdir(parents=True, exist_ok=True)
    json_path = report_dir / "daily_volume_report.json"
    md_path = report_dir / "daily_volume_report.md"

    tmp_json = report_dir / f".tmp_vol_{uuid.uuid4().hex[:8]}.json"
    tmp_md = report_dir / f".tmp_vol_{uuid.uuid4().hex[:8]}.md"

    md_lines = [
        f"# Daily Alert Volume Report (`{report['dataset']}`)",
        "",
        f"- **Run ID**: `{report['run_id']}`",
        f"- **Day Definition**: `{report['day_definition']}`",
        "",
        "## Daily Event Counts",
        "",
        "| Day | Total Auth Events | Eligible Remote Auth Events |",
        "| --- | ---: | ---: |",
    ]
    for row in report["daily_event_counts"]:
        md_lines.append(
            f"| {row['day_index']} | {row['total_auth_events']} | {row['eligible_remote_auth_events']} |"
        )

    for section_key, title in (
        ("calibration_estimates", "Calibration Window Estimates"),
        ("test_projections", "Test Window Operational Projections"),
    ):
        md_lines.extend(["", f"## {title}", ""])
        md_lines.append("| Day | Eligible | Threshold | Estimated Alerts | Alert Rate |")
        md_lines.append("| --- | ---: | ---: | ---: | ---: |")
        for est in report[section_key]["daily_estimates"]:
            md_lines.append(
                f"| {est['day_index']} | {est['eligible_events']} | "
                f"{est['candidate_threshold']:.4f} | {est['estimated_alerts']} | {est['alert_rate']:.6f} |"
            )

    tmp_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    tmp_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    tmp_json.replace(json_path)
    tmp_md.replace(md_path)
    return json_path, md_path


def run_rarity_baseline_pipeline(
    *,
    events_dir: Path,
    scores_output_dir: Path,
    report_dir: Path,
    config: PipelineConfig,
    rarity_config: RarityConfig | RollingRarityConfig,
    run_id: str | None = None,
    seed: int | None = None,
    batch_size: int = 50_000,
    logger: logging.Logger | None = None,
) -> BaselineRunResult:
    """Execute the full Phase 0 rarity baseline workflow (fit -> calibrate -> freeze -> score -> publish)."""
    splits = config.splits
    if not (splits.dev_start_s < splits.dev_end_s <= splits.test_start_s):
        raise BaselineExecutionError(
            "Invalid split boundaries: require dev_start_s < dev_end_s <= test_start_s",
            error_code="INVALID_CONFIG",
        )

    active_run_id = run_id or generate_run_id()
    active_seed = seed if seed is not None else config.reproducibility.seeds[0]
    active_logger = logger or get_logger("treatgraph.detect.rarity")
    started = time.perf_counter()

    log_stage_event(
        active_logger,
        logging.INFO,
        "Starting Phase 0 rarity baseline pipeline",
        stage="score",
        run_id=active_run_id,
    )

    loaded = load_eligible_auth_events(events_dir, batch_size=batch_size)
    if not loaded.eligible_events:
        raise BaselineExecutionError(
            f"No eligible remote-auth events found in {events_dir}",
            error_code="EMPTY_ELIGIBLE_EVENTS",
        )

    train_events = [
        ev for ev in loaded.eligible_events if ev.event_time_s < splits.dev_start_s
    ]
    calib_events = [
        ev
        for ev in loaded.eligible_events
        if splits.dev_start_s <= ev.event_time_s < splits.dev_end_s
    ]
    test_events = [
        ev for ev in loaded.eligible_events if ev.event_time_s >= splits.test_start_s
    ]

    if isinstance(rarity_config, RollingRarityConfig):
        rolling_det = RollingRarityDetector()
        fitted_r = rolling_det.fit(train_events, rarity_config, active_seed)
        calibrated_r, calib_scores = rolling_det.calibrate(fitted_r, calib_events)
        test_scores = rolling_det.score(calibrated_r, test_events)
    else:
        detector = RarityDetector()
        fitted = detector.fit(train_events, rarity_config, active_seed)
        calibrated, calib_scores = detector.calibrate(fitted, calib_events)
        test_scores = detector.score(calibrated, test_events)

    all_scores = sorted(
        [*calib_scores, *test_scores],
        key=lambda rec: (rec.event_time_s, rec.event_id),
    )

    manifest = write_scores_atomic(
        scores=all_scores,
        output_dir=scores_output_dir,
        run_id=active_run_id,
        inputs=loaded.input_sources,
        config=config,
        seed=active_seed,
    )
    volume_report = build_daily_volume_report(
        run_id=active_run_id,
        dataset=config.dataset.name,
        total_auth_by_day=loaded.total_auth_by_day,
        eligible_by_day=loaded.eligible_by_day,
        calibration_scores=calib_scores,
        test_scores=test_scores,
    )
    write_daily_volume_report_atomic(volume_report, report_dir)

    duration_ms = (time.perf_counter() - started) * 1000.0
    log_stage_event(
        active_logger,
        logging.INFO,
        "Completed Phase 0 rarity baseline pipeline",
        stage="score",
        run_id=active_run_id,
        records_processed=len(all_scores),
        duration_ms=duration_ms,
    )

    return BaselineRunResult(
        run_id=active_run_id,
        scores_dir=scores_output_dir,
        report_dir=report_dir,
        manifest=manifest,
        calibration_count=len(calib_scores),
        test_count=len(test_scores),
    )
