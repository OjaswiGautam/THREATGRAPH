"""Frozen Parquet schema loader and validation helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from treatgraph.contracts.config import find_repo_root


class SchemaContractError(RuntimeError):
    """Raised when a Parquet artifact violates a frozen contract schema."""

    def __init__(self, message: str, error_code: str = "SCHEMA_MISMATCH") -> None:
        super().__init__(message)
        self.error_code = error_code


_ARROW_TYPE_MAP: dict[str, pa.DataType] = {
    "string": pa.string(),
    "int64": pa.int64(),
    "float64": pa.float64(),
    "boolean": pa.bool_(),
}


def load_contract_json(schema_name: str = "events.schema.json") -> dict[str, Any]:
    """Load a frozen Parquet schema JSON definition from contracts/parquet_schemas/."""
    schema_path = find_repo_root() / "contracts" / "parquet_schemas" / schema_name
    if not schema_path.is_file():
        raise SchemaContractError(f"Frozen schema not found: {schema_path}")
    return json.loads(schema_path.read_text(encoding="utf-8"))


def get_events_schema_version() -> str:
    """Return the frozen schema_version string for normalized events."""
    return str(load_contract_json("events.schema.json")["schema_version"])


def _arrow_schema_from_contract(schema_name: str) -> pa.Schema:
    contract = load_contract_json(schema_name)
    fields: list[pa.Field] = []
    for col in contract["fields"]:
        col_type = col["type"]
        if col_type not in _ARROW_TYPE_MAP:
            raise SchemaContractError(f"Unsupported contract type '{col_type}' for '{col['name']}'")
        fields.append(
            pa.field(
                col["name"],
                _ARROW_TYPE_MAP[col_type],
                nullable=bool(col["nullable"]),
            )
        )
    return pa.schema(fields)


def get_events_arrow_schema() -> pa.Schema:
    """Build the exact PyArrow schema from contracts/parquet_schemas/events.schema.json."""
    return _arrow_schema_from_contract("events.schema.json")


def get_scores_schema_version() -> str:
    """Return the frozen schema_version string for detector scores."""
    return str(load_contract_json("scores.schema.json")["schema_version"])


def get_scores_arrow_schema() -> pa.Schema:
    """Build the exact PyArrow schema from contracts/parquet_schemas/scores.schema.json."""
    return _arrow_schema_from_contract("scores.schema.json")


def get_quarantine_arrow_schema() -> pa.Schema:
    """Return the PyArrow schema for M1 quarantine records."""
    return pa.schema(
        [
            pa.field("line_no", pa.int64(), nullable=False),
            pa.field("raw_line", pa.string(), nullable=False),
            pa.field("error_code", pa.string(), nullable=False),
        ]
    )


def validate_parquet_file(parquet_path: Path, expected_schema: pa.Schema) -> int:
    """Validate a written Parquet file against expected_schema and return its row count."""
    try:
        pf = pq.ParquetFile(parquet_path)
    except Exception as exc:
        raise SchemaContractError(f"Unreadable Parquet file {parquet_path}: {exc}") from exc

    actual = pf.schema_arrow
    if len(actual) != len(expected_schema):
        raise SchemaContractError(
            f"Column count mismatch in {parquet_path}: expected {len(expected_schema)}, got {len(actual)}"
        )
    for exp_field, act_field in zip(expected_schema, actual, strict=True):
        if (
            exp_field.name != act_field.name
            or exp_field.type != act_field.type
            or exp_field.nullable != act_field.nullable
        ):
            raise SchemaContractError(
                f"Schema mismatch in {parquet_path} for column '{exp_field.name}': "
                f"expected ({exp_field.type}, nullable={exp_field.nullable}), "
                f"got ({act_field.name}: {act_field.type}, nullable={act_field.nullable})"
            )
    return pf.metadata.num_rows
