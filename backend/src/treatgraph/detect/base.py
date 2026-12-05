"""Detector fit/score interface contract and v1 eligibility filtering."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True)
class EligibleEvent:
    """Immutable view of an eligible v1 remote authentication event."""

    event_id: str
    event_time_s: int
    src_host_id: str
    dst_host_id: str
    user_id: str | None


@dataclass(frozen=True)
class ScoreRecord:
    """Immutable per-event detector score matching scores.schema.json."""

    event_id: str
    event_time_s: int
    raw_score: float
    z_score: float
    percentile: float
    reasons_json: str


class DetectorArtifact(Protocol):
    """Marker protocol for immutable fitted detector artifacts."""

    @property
    def seed(self) -> int: ...


class BaseDetector(Protocol):
    """Protocol for offline Phase 0-2 detectors separating fit/score from I/O."""

    def fit(
        self,
        events: Sequence[EligibleEvent],
        config: Any,
        seed: int,
    ) -> DetectorArtifact:
        """Fit an immutable artifact using only strictly historical training events."""
        ...

    def score(
        self,
        artifact: DetectorArtifact,
        events: Sequence[EligibleEvent],
    ) -> list[ScoreRecord]:
        """Score eligible events without mutating the fitted artifact."""
        ...


def is_eligible_remote_auth(row: Mapping[str, Any]) -> bool:
    """Return True iff row is an eligible v1 remote authentication event."""
    if row.get("source") != "auth":
        return False
    src_host = row.get("src_host_id")
    dst_host = row.get("dst_host_id")
    if not src_host or not dst_host:
        return False
    return str(src_host) != str(dst_host)


def filter_eligible_events(rows: Iterable[Mapping[str, Any]]) -> list[EligibleEvent]:
    """Filter raw event mappings to eligible v1 remote authentication events."""
    eligible: list[EligibleEvent] = []
    for row in rows:
        if not is_eligible_remote_auth(row):
            continue
        user_val = row.get("user_id")
        eligible.append(
            EligibleEvent(
                event_id=str(row["event_id"]),
                event_time_s=int(row["event_time_s"]),
                src_host_id=str(row["src_host_id"]),
                dst_host_id=str(row["dst_host_id"]),
                user_id=str(user_val) if user_val is not None else None,
            )
        )
    return eligible
