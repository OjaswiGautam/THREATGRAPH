"""Configuration loading, hashing, and deterministic run metadata utilities."""

from __future__ import annotations

import hashlib
import json
import subprocess
import uuid
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, ValidationError, field_validator


class ConfigError(RuntimeError):
    """Raised when configuration loading or validation fails."""

    def __init__(self, message: str, error_code: str = "INVALID_CONFIG") -> None:
        super().__init__(message)
        self.error_code = error_code


class DatasetConfig(BaseModel):
    name: str = Field(min_length=1)
    origin_s: int = Field(ge=0)
    sources_v1: list[str] = Field(min_length=1)


class SplitsConfig(BaseModel):
    calibration_window_days: int = Field(ge=1)
    dev_start_s: int = Field(ge=0)
    dev_end_s: int = Field(gt=0)
    test_start_s: int = Field(gt=0)


class ReproducibilityConfig(BaseModel):
    seeds: list[int] = Field(min_length=1)
    quarantine_max_ratio: float = Field(default=0.001, ge=0.0, le=1.0)

    @field_validator("quarantine_max_ratio")
    @classmethod
    def _validate_ratio(cls, value: float) -> float:
        if not (0.0 <= value <= 1.0):
            raise ValueError("quarantine_max_ratio must be between 0.0 and 1.0")
        return value


class PipelineConfig(BaseModel):
    dataset: DatasetConfig
    splits: SplitsConfig
    reproducibility: ReproducibilityConfig


def find_repo_root(start: Path | None = None) -> Path:
    """Locate the repository root containing `contracts/` and `configs/`."""
    current = (start or Path(__file__)).resolve()
    for candidate in (current, *current.parents):
        if (candidate / "contracts").is_dir() and (candidate / "configs").is_dir():
            return candidate
    raise ConfigError("Could not locate repository root containing contracts/ and configs/")


def load_config(config_path: Path | None = None) -> PipelineConfig:
    """Load and validate pipeline YAML configuration."""
    resolved = config_path or (find_repo_root() / "configs" / "base.yaml")
    if not resolved.is_file():
        raise ConfigError(f"Configuration file not found: {resolved}", error_code="INPUT_INTEGRITY")
    try:
        raw = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"Malformed YAML configuration: {resolved}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"Configuration root must be a mapping: {resolved}")
    try:
        return PipelineConfig.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(f"Invalid configuration schema in {resolved}: {exc}") from exc


def compute_config_hash(config: PipelineConfig) -> str:
    """Compute a deterministic SHA-256 hash of the validated configuration."""
    canonical = json.dumps(config.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def get_code_version(repo_root: Path | None = None) -> str:
    """Return the current git commit hash if available, otherwise package version."""
    root = repo_root or find_repo_root()
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=root,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
        ).strip()
        if out:
            return out
    except (OSError, subprocess.SubprocessError):
        pass
    return "0.1.0"


def generate_run_id() -> str:
    """Generate a unique run identifier string."""
    return str(uuid.uuid4())
