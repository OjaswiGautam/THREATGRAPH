"""Phase 0: Red-team label join with explicit match-rate and duplicate reporting."""

from __future__ import annotations

import logging
import time
import uuid
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from pydantic import BaseModel, Field

from treatgraph.contracts.config import PipelineConfig, find_repo_root, generate_run_id
from treatgraph.contracts.logging import get_logger, log_stage_event
from treatgraph.contracts.schemas import get_events_arrow_schema, validate_parquet_file

DEFAULT_LABELS_REL_PATH = Path("data") / "labels" / "lanl_cyber1" / "redteam.txt"
REDTEAM_FIELD_COUNT = 4

LabelKey = tuple[int, str | None, str, str | None]


class LabelJoinError(RuntimeError):
    """Raised when M9 red-team label join fails."""

    def __init__(self, message: str, error_code: str = "LABEL_JOIN_FAILED") -> None:
        super().__init__(message)
        self.error_code = error_code


class DuplicateHandlingSummary(BaseModel):
    policy: str = "deduplicate_by_4tuple_key"
    duplicate_key_groups: int
    duplicate_label_records: int
    multi_match_label_count: int
    matched_event_count: int


class LabelJoinReport(BaseModel):
    run_id: str
    dataset: str
    total_label_records: int
    unique_label_records: int
    duplicate_label_records: int
    matched_records: int
    unmatched_records: int
    match_rate: float
    match_rate_denominator: str = "unique_label_records"
    events_scanned: int
    matched_event_count: int
    duplicate_handling_summary: DuplicateHandlingSummary
    notes: list[str] = Field(default_factory=list)


@dataclass(frozen=True)
class LabelJoinResult:
    report: LabelJoinReport
    report_path: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def resolve_default_labels_path(dataset_name: str = "lanl_cyber1") -> Path:
    """Resolve the evaluation-only red-team labels path inside eval."""
    return find_repo_root() / "data" / "labels" / dataset_name / "redteam.txt"


def _null_if_question(value: str) -> str | None:
    stripped = value.strip()
    if stripped == "" or stripped == "?":
        return None
    return stripped


def parse_redteam_line(raw_line: str, line_no: int) -> LabelKey:
    """Parse and validate a single LANL redteam.txt line."""
    stripped = raw_line.rstrip("\r\n")
    if not stripped.strip() or "\x00" in stripped:
        raise LabelJoinError(
            f"Invalid red-team label structure at line {line_no}",
            error_code="INVALID_LABEL_FORMAT",
        )
    parts = stripped.split(",")
    if len(parts) != REDTEAM_FIELD_COUNT:
        raise LabelJoinError(
            f"Invalid red-team label field count at line {line_no}: expected {REDTEAM_FIELD_COUNT}, got {len(parts)}",
            error_code="INVALID_LABEL_FORMAT",
        )
    raw_time = parts[0].strip()
    if not raw_time.isdigit():
        raise LabelJoinError(
            f"Invalid red-team timestamp at line {line_no}",
            error_code="INVALID_LABEL_FORMAT",
        )
    event_time_s = int(raw_time)
    if event_time_s < 1:
        raise LabelJoinError(
            f"Invalid red-team timestamp (< 1) at line {line_no}",
            error_code="INVALID_LABEL_FORMAT",
        )
    src_host_id = _null_if_question(parts[2])
    if src_host_id is None:
        raise LabelJoinError(
            f"Missing required source computer in red-team label at line {line_no}",
            error_code="INVALID_LABEL_FORMAT",
        )
    user_id = _null_if_question(parts[1])
    dst_host_id = _null_if_question(parts[3])
    return (event_time_s, user_id, src_host_id, dst_host_id)


def load_redteam_labels(labels_path: Path) -> tuple[int, Counter[LabelKey]]:
    """Read redteam.txt and return (total_records, Counter[LabelKey])."""
    if not labels_path.is_file():
        raise LabelJoinError(
            f"Red-team label file not found: {labels_path}",
            error_code="INPUT_INTEGRITY",
        )
    total_records = 0
    key_counts: Counter[LabelKey] = Counter()
    with labels_path.open("r", encoding="utf-8", errors="replace") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            if raw_line.strip() == "" and line_no == 1:
                continue
            total_records += 1
            key = parse_redteam_line(raw_line, line_no)
            key_counts[key] += 1
    return total_records, key_counts


def join_redteam_labels(
    *,
    events_dir: Path,
    config: PipelineConfig,
    labels_path: Path | None = None,
    report_output_path: Path | None = None,
    run_id: str | None = None,
    batch_size: int = 50_000,
    logger: logging.Logger | None = None,
) -> LabelJoinResult:
    """Join red-team labels to normalized auth events and produce deterministic report."""
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    if not events_dir.is_dir():
        raise LabelJoinError(
            f"Normalized events directory not found: {events_dir}",
            error_code="INPUT_INTEGRITY",
        )

    active_run_id = run_id or generate_run_id()
    active_logger = logger or get_logger("treatgraph.eval")
    started = time.perf_counter()

    resolved_labels_path = labels_path or resolve_default_labels_path(config.dataset.name)

    log_stage_event(
        active_logger,
        logging.INFO,
        "Starting M9 isolated red-team label join",
        stage="label-join",
        run_id=active_run_id,
    )

    events_scanned = 0
    try:
        total_label_records, key_counts = load_redteam_labels(resolved_labels_path)
        unique_keys = set(key_counts.keys())
        unique_label_records = len(unique_keys)
        duplicate_label_records = total_label_records - unique_label_records
        duplicate_key_groups = sum(1 for count in key_counts.values() if count > 1)

        matched_event_counts_by_key: Counter[LabelKey] = Counter()
        events_schema = get_events_arrow_schema()
        parquet_files = sorted(events_dir.rglob("*.parquet"))

        for pq_file in parquet_files:
            validate_parquet_file(pq_file, events_schema)
            if not unique_keys:
                pf = pq.ParquetFile(pq_file)
                events_scanned += pf.metadata.num_rows
                continue

            pf = pq.ParquetFile(pq_file)
            for batch in pf.iter_batches(
                batch_size=batch_size,
                columns=["source", "event_time_s", "user_id", "src_host_id", "dst_host_id"],
            ):
                data = batch.to_pydict()
                n_rows = batch.num_rows
                events_scanned += n_rows
                sources = data["source"]
                times = data["event_time_s"]
                users = data["user_id"]
                src_hosts = data["src_host_id"]
                dst_hosts = data["dst_host_id"]

                for idx in range(n_rows):
                    if sources[idx] != "auth":
                        continue
                    key: LabelKey = (
                        times[idx],
                        users[idx],
                        src_hosts[idx],
                        dst_hosts[idx],
                    )
                    if key in unique_keys:
                        matched_event_counts_by_key[key] += 1

        matched_records = len(matched_event_counts_by_key)
        unmatched_records = unique_label_records - matched_records
        match_rate = (
            round(matched_records / unique_label_records, 6)
            if unique_label_records > 0
            else 0.0
        )
        matched_event_count = sum(matched_event_counts_by_key.values())
        multi_match_label_count = sum(
            1 for count in matched_event_counts_by_key.values() if count > 1
        )

        report = LabelJoinReport(
            run_id=active_run_id,
            dataset=config.dataset.name,
            total_label_records=total_label_records,
            unique_label_records=unique_label_records,
            duplicate_label_records=duplicate_label_records,
            matched_records=matched_records,
            unmatched_records=unmatched_records,
            match_rate=match_rate,
            events_scanned=events_scanned,
            matched_event_count=matched_event_count,
            duplicate_handling_summary=DuplicateHandlingSummary(
                duplicate_key_groups=duplicate_key_groups,
                duplicate_label_records=duplicate_label_records,
                multi_match_label_count=multi_match_label_count,
                matched_event_count=matched_event_count,
            ),
        )

        if report_output_path is not None:
            report_output_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = report_output_path.parent / f".tmp_{report_output_path.name}_{uuid.uuid4().hex[:8]}"
            tmp_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
            tmp_path.replace(report_output_path)
    except Exception as exc:
        duration_ms = (time.perf_counter() - started) * 1000.0
        log_stage_event(
            active_logger,
            logging.ERROR,
            f"M9 label join failed: {type(exc).__name__}",
            stage="label-join",
            run_id=active_run_id,
            error_code=getattr(exc, "error_code", "LABEL_JOIN_FAILED"),
            records_processed=events_scanned,
            duration_ms=duration_ms,
        )
        raise

    duration_ms = (time.perf_counter() - started) * 1000.0
    log_stage_event(
        active_logger,
        logging.INFO,
        "Completed M9 red-team label join",
        stage="label-join",
        run_id=active_run_id,
        records_processed=events_scanned,
        duration_ms=duration_ms,
    )

    return LabelJoinResult(report=report, report_path=report_output_path)
