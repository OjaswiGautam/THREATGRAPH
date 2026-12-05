"""Atomic stage staging, SHA-256 checksums, and manifest publication utilities."""

from __future__ import annotations

import hashlib
import shutil
import uuid
from pathlib import Path

import pyarrow as pa

from treatgraph.contracts.manifest import ManifestFile, StageManifest
from treatgraph.contracts.schemas import validate_parquet_file


class AtomicPublishError(RuntimeError):
    """Raised when staging, validation, or atomic directory publication fails."""

    def __init__(self, message: str, error_code: str = "PUBLISH_FAILED") -> None:
        super().__init__(message)
        self.error_code = error_code


def compute_sha256(file_path: Path) -> str:
    """Compute hex SHA-256 digest of a file in bounded chunks."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while chunk := handle.read(65536):
            digest.update(chunk)
    return digest.hexdigest()


def create_staging_dir(target_dir: Path) -> Path:
    """Create a sibling temporary staging directory on the same filesystem."""
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = target_dir.parent / f".staging_{target_dir.name}_{uuid.uuid4().hex[:12]}"
    staging.mkdir(parents=True, exist_ok=False)
    return staging


def build_stage_manifest(
    *,
    staging_dir: Path,
    run_id: str,
    stage: str,
    schema_version: str,
    inputs: list[str],
    config_hash: str,
    code_version: str,
    seed: int,
    expected_schema: pa.Schema,
) -> StageManifest:
    """Validate all Parquet files under staging_dir and build a StageManifest."""
    parquet_files = sorted(staging_dir.rglob("*.parquet"))
    manifest_files: list[ManifestFile] = []
    for pq_file in parquet_files:
        row_count = validate_parquet_file(pq_file, expected_schema)
        rel_path = pq_file.relative_to(staging_dir).as_posix()
        manifest_files.append(
            ManifestFile(
                path=rel_path,
                row_count=row_count,
                sha256=compute_sha256(pq_file),
            )
        )

    return StageManifest(
        run_id=run_id,
        stage=stage,
        schema_version=schema_version,
        inputs=inputs,
        files=manifest_files,
        config_hash=config_hash,
        code_version=code_version,
        seed=seed,
    )


def publish_staging_dir(staging_dir: Path, target_dir: Path) -> None:
    """Atomically publish staging_dir to target_dir, preserving existing target on failure."""
    backup_dir: Path | None = None
    try:
        if target_dir.exists():
            backup_dir = target_dir.parent / f".backup_{target_dir.name}_{uuid.uuid4().hex[:12]}"
            target_dir.replace(backup_dir)
        staging_dir.replace(target_dir)
    except OSError as exc:
        if backup_dir is not None and backup_dir.exists() and not target_dir.exists():
            try:
                backup_dir.replace(target_dir)
            except OSError:
                pass
        raise AtomicPublishError(f"Failed atomic publish to {target_dir}: {exc}") from exc
    finally:
        if backup_dir is not None and backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
