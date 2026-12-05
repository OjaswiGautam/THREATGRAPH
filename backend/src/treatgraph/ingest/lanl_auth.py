"""Phase 0: LANL auth.txt streaming parser -> partitioned Parquet."""

from __future__ import annotations

import logging
import shutil
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from treatgraph.contracts.atomic import (
    build_stage_manifest,
    compute_sha256,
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
    get_events_schema_version,
)
from treatgraph.ingest.quarantine import (
    INVALID_DATA_TYPE,
    INVALID_FIELD_COUNT,
    INVALID_RECORD_STRUCTURE,
    INVALID_REQUIRED_FIELD,
    INVALID_TIMESTAMP,
    QuarantineWriter,
)

SECONDS_PER_DAY = 86_400
AUTH_FIELD_COUNT = 9


class IngestError(RuntimeError):
    """Raised when LANL authentication ingestion fails."""

    def __init__(self, message: str, error_code: str = "INPUT_INTEGRITY") -> None:
        super().__init__(message)
        self.error_code = error_code


@dataclass(frozen=True)
class IngestResult:
    run_id: str
    output_dir: Path
    quarantine_dir: Path
    manifest: StageManifest
    total_rows: int
    valid_rows: int
    rejected_rows: int
    malformed_rate: float


def _null_if_question(value: str) -> str | None:
    stripped = value.strip()
    if stripped == "" or stripped == "?":
        return None
    return stripped


def parse_auth_line(
    raw_line: str,
    line_no: int,
    dataset_name: str,
) -> tuple[dict[str, Any] | None, str | None]:
    """Parse and validate one LANL auth.txt line according to the frozen event contract."""
    stripped_line = raw_line.rstrip("\r\n")
    if not stripped_line.strip() or "\x00" in stripped_line:
        return None, INVALID_RECORD_STRUCTURE

    parts = stripped_line.split(",")
    if len(parts) != AUTH_FIELD_COUNT:
        return None, INVALID_FIELD_COUNT

    raw_time = parts[0].strip()
    if not raw_time.isdigit():
        return None, INVALID_TIMESTAMP
    event_time_s = int(raw_time)
    if event_time_s < 1:
        return None, INVALID_TIMESTAMP

    src_host_id = _null_if_question(parts[3])
    if src_host_id is None:
        return None, INVALID_REQUIRED_FIELD

    raw_success = parts[8].strip()
    if raw_success == "Success":
        success: bool | None = True
    elif raw_success == "Fail":
        success = False
    elif raw_success == "?":
        success = None
    else:
        return None, INVALID_DATA_TYPE

    record: dict[str, Any] = {
        "event_id": f"{dataset_name}:auth:{line_no}",
        "source": "auth",
        "event_time_s": event_time_s,
        "src_host_id": src_host_id,
        "dst_host_id": _null_if_question(parts[4]),
        "user_id": _null_if_question(parts[1]),
        "dst_user_id": _null_if_question(parts[2]),
        "auth_type": _null_if_question(parts[5]),
        "logon_type": _null_if_question(parts[6]),
        "orientation": _null_if_question(parts[7]),
        "success": success,
    }
    return record, None


def _flush_day_buffers(
    *,
    day_buffers: dict[int, list[dict[str, Any]]],
    day_part_counts: dict[int, int],
    staging_dir: Path,
    schema: pa.Schema,
) -> None:
    for day, rows in day_buffers.items():
        if not rows:
            continue
        day_dir = staging_dir / "source=auth" / f"day={day}"
        day_dir.mkdir(parents=True, exist_ok=True)
        part_idx = day_part_counts[day]
        part_path = day_dir / f"part-{part_idx:05d}.parquet"
        columns = {field.name: [row[field.name] for row in rows] for field in schema}
        table = pa.Table.from_pydict(columns, schema=schema)
        pq.write_table(table, part_path)
        day_part_counts[day] = part_idx + 1
    day_buffers.clear()


def ingest_lanl_auth(
    *,
    auth_path: Path,
    events_output_dir: Path,
    quarantine_output_dir: Path,
    config: PipelineConfig,
    run_id: str | None = None,
    batch_size: int = 50_000,
    logger: logging.Logger | None = None,
) -> IngestResult:
    """Stream LANL auth.txt into day-partitioned Parquet with quarantine & atomic publish."""
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    if not auth_path.is_file():
        raise IngestError(f"LANL auth input file not found: {auth_path}", error_code="INPUT_INTEGRITY")

    active_run_id = run_id or generate_run_id()
    active_logger = logger or get_logger("treatgraph.ingest")
    started = time.perf_counter()

    log_stage_event(
        active_logger,
        logging.INFO,
        "Starting M1 LANL authentication ingestion",
        stage="ingest",
        run_id=active_run_id,
    )

    events_schema = get_events_arrow_schema()
    schema_version = get_events_schema_version()
    config_hash = compute_config_hash(config)
    code_version = get_code_version()
    seed = config.reproducibility.seeds[0]
    dataset_name = config.dataset.name

    input_sha256 = compute_sha256(auth_path)
    inputs_meta = [f"{auth_path.as_posix()}#sha256={input_sha256}"]

    staging_events_dir = create_staging_dir(events_output_dir)
    quarantine_writer = QuarantineWriter(quarantine_output_dir, batch_size=min(batch_size, 10_000))

    day_buffers: dict[int, list[dict[str, Any]]] = defaultdict(list)
    day_part_counts: dict[int, int] = defaultdict(int)
    buffered_count = 0
    total_rows = 0
    valid_rows = 0

    try:
        try:
            with auth_path.open("r", encoding="utf-8", errors="replace") as handle:
                for line_no, raw_line in enumerate(handle, start=1):
                    total_rows += 1
                    record, err_code = parse_auth_line(raw_line, line_no, dataset_name)
                    if err_code is not None or record is None:
                        quarantine_writer.add(
                            line_no=line_no,
                            raw_line=raw_line.rstrip("\r\n"),
                            error_code=err_code or INVALID_RECORD_STRUCTURE,
                        )
                        continue

                    day = record["event_time_s"] // SECONDS_PER_DAY
                    day_buffers[day].append(record)
                    valid_rows += 1
                    buffered_count += 1

                    if buffered_count >= batch_size:
                        _flush_day_buffers(
                            day_buffers=day_buffers,
                            day_part_counts=day_part_counts,
                            staging_dir=staging_events_dir,
                            schema=events_schema,
                        )
                        buffered_count = 0
        except OSError as exc:
            raise IngestError(f"Failed reading input file {auth_path}: {exc}") from exc

        _flush_day_buffers(
            day_buffers=day_buffers,
            day_part_counts=day_part_counts,
            staging_dir=staging_events_dir,
            schema=events_schema,
        )

        malformed_rate = quarantine_writer.check_threshold(
            total_rows=total_rows,
            max_ratio=config.reproducibility.quarantine_max_ratio,
        )

        manifest = build_stage_manifest(
            staging_dir=staging_events_dir,
            run_id=active_run_id,
            stage="ingest",
            schema_version=schema_version,
            inputs=inputs_meta,
            config_hash=config_hash,
            code_version=code_version,
            seed=seed,
            expected_schema=events_schema,
        )
        (staging_events_dir / "manifest.json").write_text(
            manifest.model_dump_json(indent=2),
            encoding="utf-8",
        )

        quarantine_writer.finalize_and_publish(
            run_id=active_run_id,
            inputs=inputs_meta,
            config_hash=config_hash,
            code_version=code_version,
            seed=seed,
        )
        publish_staging_dir(staging_events_dir, events_output_dir)
    except Exception as exc:
        quarantine_writer.cleanup()
        if staging_events_dir.exists():
            shutil.rmtree(staging_events_dir, ignore_errors=True)
        duration_ms = (time.perf_counter() - started) * 1000.0
        log_stage_event(
            active_logger,
            logging.ERROR,
            f"M1 ingestion failed: {type(exc).__name__}",
            stage="ingest",
            run_id=active_run_id,
            error_code=getattr(exc, "error_code", "INGEST_FAILED"),
            records_processed=total_rows,
            records_rejected=quarantine_writer.rejected_count,
            duration_ms=duration_ms,
        )
        raise

    duration_ms = (time.perf_counter() - started) * 1000.0
    log_stage_event(
        active_logger,
        logging.INFO,
        "Completed M1 LANL authentication ingestion",
        stage="ingest",
        run_id=active_run_id,
        records_processed=total_rows,
        records_rejected=quarantine_writer.rejected_count,
        duration_ms=duration_ms,
    )

    return IngestResult(
        run_id=active_run_id,
        output_dir=events_output_dir,
        quarantine_dir=quarantine_output_dir,
        manifest=manifest,
        total_rows=total_rows,
        valid_rows=valid_rows,
        rejected_rows=quarantine_writer.rejected_count,
        malformed_rate=malformed_rate,
    )
