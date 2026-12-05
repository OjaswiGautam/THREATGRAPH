"""Deterministic UUIDv5 entity ID resolver with domain/account normalization."""

from __future__ import annotations

import logging
import shutil
import time
import uuid
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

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
from treatgraph.contracts.enums import EntityType
from treatgraph.contracts.logging import get_logger, log_stage_event
from treatgraph.contracts.manifest import StageManifest
from treatgraph.contracts.schemas import (
    get_events_arrow_schema,
    get_events_schema_version,
    validate_parquet_file,
)

TREATGRAPH_ENTITY_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_DNS, "treatgraph.entity.v1")

_BUILTIN_SERVICE_ACCOUNTS = frozenset(
    {
        "local service",
        "network service",
        "system",
        "localsystem",
        "aspnet",
        "krbtgt",
    }
)
_SERVICE_PREFIXES = ("svc_", "svc-", "service_", "service-", "iusr_", "iwam_")


class EntityResolutionError(RuntimeError):
    """Raised when M2 entity resolution fails."""

    def __init__(self, message: str, error_code: str = "ENTITY_FAILED") -> None:
        super().__init__(message)
        self.error_code = error_code


class IdentityCategory(StrEnum):
    MACHINE_ACCOUNT = "machine_account"
    ANONYMOUS_LOGON = "anonymous_logon"
    SERVICE_ACCOUNT = "service_account"
    USER = "user"
    HOST = "host"


@dataclass(frozen=True)
class ResolvedIdentity:
    entity_id: str
    entity_type: EntityType
    canonical_key: str
    category: IdentityCategory


@dataclass(frozen=True)
class EntityResolutionResult:
    run_id: str
    input_dir: Path
    output_dir: Path
    manifest: StageManifest
    events_processed: int
    unique_entities_resolved: int


def normalize_identity(value: str) -> str:
    """Idempotently normalize whitespace, casing, and domain qualification."""
    collapsed = " ".join(value.strip().split()).lower()
    if not collapsed:
        return ""
    if "\\" in collapsed:
        domain_part, account_part = collapsed.split("\\", 1)
        domain_part = domain_part.rstrip(".")
        return f"{account_part}@{domain_part}" if domain_part else account_part
    if "@" in collapsed:
        local_part, domain_part = collapsed.split("@", 1)
        domain_part = domain_part.rstrip(".")
        return f"{local_part}@{domain_part}" if domain_part else local_part
    return collapsed.rstrip(".")


def compute_entity_uuid(dataset: str, entity_type: EntityType, canonical_key: str) -> str:
    """Compute deterministic UUIDv5 from (dataset, entity_type, canonical_natural_key)."""
    payload = f"{dataset}|{entity_type.value}|{canonical_key}"
    return str(uuid.uuid5(TREATGRAPH_ENTITY_NAMESPACE, payload))


def classify_and_resolve(
    raw_value: str | None,
    *,
    dataset: str,
    default_type: EntityType,
) -> ResolvedIdentity | None:
    """Classify an identity string and return its deterministic UUIDv5 resolution."""
    if raw_value is None:
        return None
    norm = normalize_identity(raw_value)
    if not norm:
        return None

    if "@" in norm:
        local_part, domain_part = norm.split("@", 1)
    else:
        local_part, domain_part = norm, None

    if local_part == "anonymous logon":
        canonical_key = (
            f"special:anonymous_logon@{domain_part}"
            if domain_part
            else "special:anonymous_logon"
        )
        return ResolvedIdentity(
            entity_id=compute_entity_uuid(dataset, EntityType.USER, canonical_key),
            entity_type=EntityType.USER,
            canonical_key=canonical_key,
            category=IdentityCategory.ANONYMOUS_LOGON,
        )

    if local_part.endswith("$") and len(local_part) > 1:
        return ResolvedIdentity(
            entity_id=compute_entity_uuid(dataset, EntityType.HOST, norm),
            entity_type=EntityType.HOST,
            canonical_key=norm,
            category=IdentityCategory.MACHINE_ACCOUNT,
        )

    if local_part in _BUILTIN_SERVICE_ACCOUNTS or local_part.startswith(_SERVICE_PREFIXES):
        return ResolvedIdentity(
            entity_id=compute_entity_uuid(dataset, EntityType.USER, norm),
            entity_type=EntityType.USER,
            canonical_key=norm,
            category=IdentityCategory.SERVICE_ACCOUNT,
        )

    category = (
        IdentityCategory.HOST if default_type == EntityType.HOST else IdentityCategory.USER
    )
    return ResolvedIdentity(
        entity_id=compute_entity_uuid(dataset, default_type, norm),
        entity_type=default_type,
        canonical_key=norm,
        category=category,
    )


def resolve_entity_id(
    raw_value: str | None,
    *,
    dataset: str,
    default_type: EntityType,
) -> str | None:
    """Resolve a raw identity value directly to its UUIDv5 string or None."""
    resolved = classify_and_resolve(raw_value, dataset=dataset, default_type=default_type)
    return resolved.entity_id if resolved is not None else None


def resolve_events_parquet(
    *,
    events_input_dir: Path,
    events_output_dir: Path,
    config: PipelineConfig,
    run_id: str | None = None,
    batch_size: int = 50_000,
    logger: logging.Logger | None = None,
) -> EntityResolutionResult:
    """Stream normalized events Parquet, resolve entity IDs, and publish atomically."""
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    if not events_input_dir.is_dir():
        raise EntityResolutionError(
            f"Events input directory not found: {events_input_dir}",
            error_code="INPUT_INTEGRITY",
        )

    parquet_files = sorted(events_input_dir.rglob("*.parquet"))
    if not parquet_files:
        raise EntityResolutionError(
            f"No Parquet event files found in {events_input_dir}",
            error_code="INPUT_INTEGRITY",
        )

    active_run_id = run_id or generate_run_id()
    active_logger = logger or get_logger("treatgraph.entity")
    started = time.perf_counter()

    log_stage_event(
        active_logger,
        logging.INFO,
        "Starting M2 entity resolution",
        stage="entity",
        run_id=active_run_id,
    )

    events_schema = get_events_arrow_schema()
    schema_version = get_events_schema_version()
    dataset_name = config.dataset.name
    config_hash = compute_config_hash(config)
    code_version = get_code_version()
    seed = config.reproducibility.seeds[0]

    staging_dir = create_staging_dir(events_output_dir)
    events_processed = 0
    seen_entities: set[str] = set()

    try:
        for src_file in parquet_files:
            validate_parquet_file(src_file, events_schema)
            rel_path = src_file.relative_to(events_input_dir)
            dst_file = staging_dir / rel_path
            dst_file.parent.mkdir(parents=True, exist_ok=True)

            pf = pq.ParquetFile(src_file)
            writer: pq.ParquetWriter | None = None
            try:
                for batch in pf.iter_batches(batch_size=batch_size):
                    data = batch.to_pydict()
                    n_rows = batch.num_rows
                    events_processed += n_rows

                    for col_name, default_type in (
                        ("src_host_id", EntityType.HOST),
                        ("dst_host_id", EntityType.HOST),
                        ("user_id", EntityType.USER),
                        ("dst_user_id", EntityType.USER),
                    ):
                        resolved_col: list[str | None] = []
                        for val in data[col_name]:
                            eid = resolve_entity_id(
                                val,
                                dataset=dataset_name,
                                default_type=default_type,
                            )
                            if eid is not None:
                                seen_entities.add(eid)
                            resolved_col.append(eid)
                        data[col_name] = resolved_col

                    out_table = pa.Table.from_pydict(data, schema=events_schema)
                    if writer is None:
                        writer = pq.ParquetWriter(dst_file, events_schema)
                    writer.write_table(out_table)

                if writer is None:
                    empty_table = pa.Table.from_pydict(
                        {field.name: [] for field in events_schema},
                        schema=events_schema,
                    )
                    pq.write_table(empty_table, dst_file)
            finally:
                if writer is not None:
                    writer.close()

        input_manifest = events_input_dir / "manifest.json"
        inputs_meta = (
            [input_manifest.as_posix()]
            if input_manifest.is_file()
            else [events_input_dir.as_posix()]
        )

        manifest = build_stage_manifest(
            staging_dir=staging_dir,
            run_id=active_run_id,
            stage="entity",
            schema_version=schema_version,
            inputs=inputs_meta,
            config_hash=config_hash,
            code_version=code_version,
            seed=seed,
            expected_schema=events_schema,
        )
        (staging_dir / "manifest.json").write_text(
            manifest.model_dump_json(indent=2),
            encoding="utf-8",
        )
        publish_staging_dir(staging_dir, events_output_dir)
    except Exception as exc:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        duration_ms = (time.perf_counter() - started) * 1000.0
        log_stage_event(
            active_logger,
            logging.ERROR,
            f"M2 entity resolution failed: {type(exc).__name__}",
            stage="entity",
            run_id=active_run_id,
            error_code=getattr(exc, "error_code", "ENTITY_FAILED"),
            records_processed=events_processed,
            duration_ms=duration_ms,
        )
        raise

    duration_ms = (time.perf_counter() - started) * 1000.0
    log_stage_event(
        active_logger,
        logging.INFO,
        "Completed M2 entity resolution",
        stage="entity",
        run_id=active_run_id,
        records_processed=events_processed,
        duration_ms=duration_ms,
    )

    return EntityResolutionResult(
        run_id=active_run_id,
        input_dir=events_input_dir,
        output_dir=events_output_dir,
        manifest=manifest,
        events_processed=events_processed,
        unique_entities_resolved=len(seen_entities),
    )
