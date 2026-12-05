"""Phase 0/1: Rolling-baseline first-seen and frequency detector."""

from __future__ import annotations

import json
import math
from bisect import bisect_right
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Literal

import yaml
from pydantic import BaseModel, Field, ValidationError

from treatgraph.contracts.config import ConfigError, find_repo_root
from treatgraph.detect.base import EligibleEvent, ScoreRecord

HostPair = tuple[str, str]
UserHostPair = tuple[str, str]


class RarityConfig(BaseModel):
    """Configuration for the Phase 0/1 rarity baseline detector."""

    detector: Literal["rarity"] = "rarity"
    baseline_mode: Literal["rolling_expanding"] = "rolling_expanding"
    window_days: int = Field(default=7, ge=1)
    min_lag_hours: int = Field(default=24, ge=0)


def load_rarity_config(config_path: Path | None = None) -> RarityConfig:
    """Load and validate configs/detectors/rarity.yaml."""
    resolved = config_path or (find_repo_root() / "configs" / "detectors" / "rarity.yaml")
    if not resolved.is_file():
        raise ConfigError(
            f"Rarity detector configuration not found: {resolved}",
            error_code="INPUT_INTEGRITY",
        )
    try:
        raw = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"Malformed YAML in {resolved}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"Rarity config root must be a mapping: {resolved}")
    try:
        return RarityConfig.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(f"Invalid rarity configuration in {resolved}: {exc}") from exc


@dataclass(frozen=True)
class FrozenCalibrationStats:
    """Immutable calibration-window score distribution frozen before test scoring."""

    mean: float
    std: float
    sorted_raw_scores: tuple[float, ...]


@dataclass(frozen=True)
class RarityArtifact:
    """Immutable fitted rarity detector state."""

    config: RarityConfig
    seed: int
    src_dst_counts: Mapping[HostPair, int]
    user_dst_counts: Mapping[UserHostPair, int]
    calibration: FrozenCalibrationStats | None = None


def _pair_score(prior_count: int) -> tuple[float, bool, float]:
    """Compute (pair_score, is_first_seen, freq_score) from strictly-prior count."""
    is_first_seen = prior_count == 0
    first_seen_score = 1.0 if is_first_seen else 0.0
    freq_score = 1.0 / (1.0 + math.log1p(prior_count))
    combined = 0.5 * first_seen_score + 0.5 * freq_score
    return combined, is_first_seen, freq_score


def _group_by_timestamp(events: Sequence[EligibleEvent]) -> list[tuple[int, list[EligibleEvent]]]:
    """Deterministically group events by ascending event_time_s, sorted by event_id within ties."""
    ordered = sorted(events, key=lambda ev: (ev.event_time_s, ev.event_id))
    grouped: dict[int, list[EligibleEvent]] = defaultdict(list)
    for ev in ordered:
        grouped[ev.event_time_s].append(ev)
    return sorted(grouped.items(), key=lambda item: item[0])


def _compute_raw_score_and_reasons(
    event: EligibleEvent,
    src_dst_counts: Mapping[HostPair, int],
    user_dst_counts: Mapping[UserHostPair, int],
) -> tuple[float, str]:
    src_pair: HostPair = (event.src_host_id, event.dst_host_id)
    src_prior = src_dst_counts.get(src_pair, 0)
    src_score, src_first, _ = _pair_score(src_prior)

    pair_scores = [src_score]
    if event.user_id is not None:
        user_pair: UserHostPair = (event.user_id, event.dst_host_id)
        user_prior = user_dst_counts.get(user_pair, 0)
        user_score, user_first, _ = _pair_score(user_prior)
        pair_scores.append(user_score)
        user_payload: dict[str, object] = {
            "present": True,
            "first_seen": user_first,
            "prior_count": user_prior,
            "score": round(user_score, 6),
        }
    else:
        user_payload = {
            "present": False,
            "first_seen": None,
            "prior_count": None,
            "score": None,
        }

    raw_score = sum(pair_scores) / len(pair_scores)
    reasons = {
        "detector": "rarity",
        "src_dst": {
            "first_seen": src_first,
            "prior_count": src_prior,
            "score": round(src_score, 6),
        },
        "user_dst": user_payload,
    }
    reasons_json = json.dumps(reasons, sort_keys=True, separators=(",", ":"))
    return raw_score, reasons_json


def _compute_z_and_percentile(
    raw_score: float,
    calibration: FrozenCalibrationStats | None,
) -> tuple[float, float]:
    if calibration is None or not calibration.sorted_raw_scores:
        return 0.0, 0.5
    z_score = (raw_score - calibration.mean) / calibration.std if calibration.std > 0.0 else 0.0
    rank = bisect_right(calibration.sorted_raw_scores, raw_score)
    percentile = rank / len(calibration.sorted_raw_scores)
    percentile = min(1.0, max(0.0, percentile))
    return z_score, percentile


class RarityDetector:
    """First-seen and frequency rarity detector with strict < t temporal semantics."""

    def fit(
        self,
        events: Sequence[EligibleEvent],
        config: RarityConfig,
        seed: int,
    ) -> RarityArtifact:
        """Fit immutable baseline pair counts from training-window eligible events."""
        src_counts: Counter[HostPair] = Counter()
        user_counts: Counter[UserHostPair] = Counter()
        for ev in sorted(events, key=lambda item: (item.event_time_s, item.event_id)):
            src_counts[(ev.src_host_id, ev.dst_host_id)] += 1
            if ev.user_id is not None:
                user_counts[(ev.user_id, ev.dst_host_id)] += 1

        return RarityArtifact(
            config=config,
            seed=seed,
            src_dst_counts=MappingProxyType(dict(src_counts)),
            user_dst_counts=MappingProxyType(dict(user_counts)),
            calibration=None,
        )

    def calibrate(
        self,
        artifact: RarityArtifact,
        calibration_events: Sequence[EligibleEvent],
    ) -> tuple[RarityArtifact, list[ScoreRecord]]:
        """Score calibration events with strict < t updates and freeze calibration stats."""
        working_src = Counter(artifact.src_dst_counts)
        working_user = Counter(artifact.user_dst_counts)
        raw_records: list[tuple[EligibleEvent, float, str]] = []

        for _ts, group in _group_by_timestamp(calibration_events):
            # Score every event in timestamp group against pre-group state only
            for ev in group:
                raw_score, reasons_json = _compute_raw_score_and_reasons(
                    ev, working_src, working_user
                )
                raw_records.append((ev, raw_score, reasons_json))

            # Advance historical state only after the full timestamp group is scored
            for ev in group:
                working_src[(ev.src_host_id, ev.dst_host_id)] += 1
                if ev.user_id is not None:
                    working_user[(ev.user_id, ev.dst_host_id)] += 1

        raw_values = [rec[1] for rec in raw_records]
        if raw_values:
            mean = sum(raw_values) / len(raw_values)
            variance = sum((val - mean) ** 2 for val in raw_values) / len(raw_values)
            std = math.sqrt(variance)
            frozen_stats = FrozenCalibrationStats(
                mean=mean,
                std=std,
                sorted_raw_scores=tuple(sorted(raw_values)),
            )
        else:
            frozen_stats = FrozenCalibrationStats(
                mean=0.0,
                std=0.0,
                sorted_raw_scores=(),
            )

        calib_scores: list[ScoreRecord] = []
        for ev, raw_score, reasons_json in raw_records:
            z_score, percentile = _compute_z_and_percentile(raw_score, frozen_stats)
            calib_scores.append(
                ScoreRecord(
                    event_id=ev.event_id,
                    event_time_s=ev.event_time_s,
                    raw_score=raw_score,
                    z_score=z_score,
                    percentile=percentile,
                    reasons_json=reasons_json,
                )
            )

        calibrated_artifact = RarityArtifact(
            config=artifact.config,
            seed=artifact.seed,
            src_dst_counts=MappingProxyType(dict(working_src)),
            user_dst_counts=MappingProxyType(dict(working_user)),
            calibration=frozen_stats,
        )
        return calibrated_artifact, calib_scores

    def score(
        self,
        artifact: RarityArtifact,
        events: Sequence[EligibleEvent],
    ) -> list[ScoreRecord]:
        """Score events using frozen calibration stats without mutating artifact."""
        working_src = Counter(artifact.src_dst_counts)
        working_user = Counter(artifact.user_dst_counts)
        scores: list[ScoreRecord] = []

        for _ts, group in _group_by_timestamp(events):
            for ev in group:
                raw_score, reasons_json = _compute_raw_score_and_reasons(
                    ev, working_src, working_user
                )
                z_score, percentile = _compute_z_and_percentile(raw_score, artifact.calibration)
                scores.append(
                    ScoreRecord(
                        event_id=ev.event_id,
                        event_time_s=ev.event_time_s,
                        raw_score=raw_score,
                        z_score=z_score,
                        percentile=percentile,
                        reasons_json=reasons_json,
                    )
                )

            for ev in group:
                working_src[(ev.src_host_id, ev.dst_host_id)] += 1
                if ev.user_id is not None:
                    working_user[(ev.user_id, ev.dst_host_id)] += 1

        return scores
