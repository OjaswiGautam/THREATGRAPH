from datetime import UTC, datetime

from pydantic import BaseModel, Field


class ManifestFile(BaseModel):
    path: str
    row_count: int
    sha256: str


class StageManifest(BaseModel):
    run_id: str
    stage: str
    schema_version: str = "1.0.0"
    inputs: list[str] = Field(default_factory=list)
    files: list[ManifestFile] = Field(default_factory=list)
    config_hash: str
    code_version: str
    seed: int
    created_at: str = Field(
        default_factory=lambda: datetime.now(UTC).isoformat()
    )
