"""Malformed row quarantine writer and threshold enforcement for M1 ingestion."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from treatgraph.contracts.atomic import (
    build_stage_manifest,
    create_staging_dir,
    publish_staging_dir,
)
from treatgraph.contracts.schemas import get_quarantine_arrow_schema

INVALID_FIELD_COUNT = "INVALID_FIELD_COUNT"
INVALID_TIMESTAMP = "INVALID_TIMESTAMP"
INVALID_REQUIRED_FIELD = "INVALID_REQUIRED_FIELD"
INVALID_DATA_TYPE = "INVALID_DATA_TYPE"
INVALID_RECORD_STRUCTURE = "INVALID_RECORD_STRUCTURE"


class QuarantineThresholdExceededError(RuntimeError):
    """Raised when the malformed-row ratio exceeds the configured maximum."""

    def __init__(
        self,
        *,
        total_rows: int,
        rejected_rows: int,
        malformed_rate: float,
        max_ratio: float,
    ) -> None:
        super().__init__(
            f"Quarantine threshold exceeded: {rejected_rows}/{total_rows} "
            f"({malformed_rate:.6f} > {max_ratio:.6f})"
        )
        self.error_code = "QUARANTINE_THRESHOLD_EXCEEDED"
        self.total_rows = total_rows
        self.rejected_rows = rejected_rows
        self.malformed_rate = malformed_rate
        self.max_ratio = max_ratio


@dataclass(frozen=True)
class QuarantineRecord:
    line_no: int
    raw_line: str
    error_code: str


class QuarantineWriter:
    """Bounded-batch writer for quarantined malformed input rows."""

    def __init__(self, target_dir: Path, *, batch_size: int = 10_000) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        self.target_dir = target_dir
        self.batch_size = batch_size
        self.schema = get_quarantine_arrow_schema()
        self.staging_dir = create_staging_dir(target_dir)
        self._buffer: list[QuarantineRecord] = []
        self._part_idx = 0
        self.rejected_count = 0

    def add(self, line_no: int, raw_line: str, error_code: str) -> None:
        """Buffer a rejected row and flush if batch_size is reached."""
        self._buffer.append(
            QuarantineRecord(line_no=line_no, raw_line=raw_line, error_code=error_code)
        )
        self.rejected_count += 1
        if len(self._buffer) >= self.batch_size:
            self.flush()

    def flush(self) -> None:
        """Write buffered quarantine rows to a Parquet part file."""
        if not self._buffer:
            return
        table = pa.Table.from_pydict(
            {
                "line_no": [r.line_no for r in self._buffer],
                "raw_line": [r.raw_line for r in self._buffer],
                "error_code": [r.error_code for r in self._buffer],
            },
            schema=self.schema,
        )
        part_path = self.staging_dir / f"part-{self._part_idx:05d}.parquet"
        pq.write_table(table, part_path)
        self._part_idx += 1
        self._buffer.clear()

    def check_threshold(self, total_rows: int, max_ratio: float) -> float:
        """Return malformed_rate and raise QuarantineThresholdExceededError if > max_ratio."""
        malformed_rate = (self.rejected_count / total_rows) if total_rows > 0 else 0.0
        if malformed_rate > max_ratio:
            raise QuarantineThresholdExceededError(
                total_rows=total_rows,
                rejected_rows=self.rejected_count,
                malformed_rate=malformed_rate,
                max_ratio=max_ratio,
            )
        return malformed_rate

    def finalize_and_publish(
        self,
        *,
        run_id: str,
        inputs: list[str],
        config_hash: str,
        code_version: str,
        seed: int,
    ) -> Path:
        """Flush remaining rows, write manifest.json, and atomically publish quarantine output."""
        self.flush()
        manifest = build_stage_manifest(
            staging_dir=self.staging_dir,
            run_id=run_id,
            stage="quarantine",
            schema_version="1.0.0",
            inputs=inputs,
            config_hash=config_hash,
            code_version=code_version,
            seed=seed,
            expected_schema=self.schema,
        )
        (self.staging_dir / "manifest.json").write_text(
            manifest.model_dump_json(indent=2),
            encoding="utf-8",
        )
        publish_staging_dir(self.staging_dir, self.target_dir)
        return self.target_dir

    def cleanup(self) -> None:
        """Remove staging directory on failure."""
        import shutil

        if self.staging_dir.exists():
            shutil.rmtree(self.staging_dir, ignore_errors=True)
