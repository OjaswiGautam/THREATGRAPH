"""Phase 1: Rolling-window first-seen and frequency rarity detector."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict, deque
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, ValidationError

from treatgraph.contracts.config import ConfigError, find_repo_root
from treatgraph.detect.base import EligibleEvent, ScoreRecord
from treatgraph.detect.rarity import FrozenCalibrationStats, _compute_z_and_percentile

SECONDS_PER_DAY = 86_400
SECONDS_PER_HOUR = 3_600

HostPair = tuple[str, str]
UserHostPair = tuple[str, str]


class RollingRarityConfig(BaseModel):
    """Configuration for the Phase 1 rolling-window rarity detector."""

    detector: Literal["rarity_rolling"] = "rarity_rolling"
    baseline_mode: Literal["rolling_window"] = "rolling_window"
    window_days: int = Field(default=7, ge=1)
    min_lag_hours: int = Field(default=0, ge=0)
    first_seen_mode: Literal["window", "global"] = "window"
    first_seen_weight: float = Field(default=0.6, ge=0.0, le=1.0)
    freq_smoothing: float = Field(default=1.0, ge=1.0)


def load_rolling_rarity_config(config_path: Path | None = None) -> RollingRarityConfig:
    """Load and validate configs/detectors/rarity_rolling.yaml."""
    resolved = config_path or (find_repo_root() / "configs" / "detectors" / "rarity_rolling.yaml")
    if not resolved.is_file():
        raise ConfigError(
            f"Rolling rarity configuration not found: {resolved}",
            error_code="INPUT_INTEGRITY",
        )
    try:
        raw = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"Malformed YAML in {resolved}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"Rolling rarity config root must be a mapping: {resolved}")
    try:
        return RollingRarityConfig.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(f"Invalid rolling rarity configuration in {resolved}: {exc}") from exc


@dataclass(frozen=True)
class RollingWindowSnapshot:
    """Immutable snapshot of rolling window entries and global seen pairs."""

    window_entries: tuple[tuple[int, HostPair, UserHostPair | None], ...]
    lag_entries: tuple[tuple[int, HostPair, UserHostPair | None], ...]
    global_src_seen: frozenset[HostPair]
    global_user_seen: frozenset[UserHostPair]


@dataclass(frozen=True)
class RollingRarityArtifact:
    """Immutable fitted rolling-baseline rarity detector artifact."""

    config: RollingRarityConfig
    seed: int
    snapshot: RollingWindowSnapshot
    calibration: FrozenCalibrationStats | None = None


class _RollingState:
    """Mutable working state used strictly inside fit/calibrate/score calls."""

    def __init__(self, config: RollingRarityConfig, snapshot: RollingWindowSnapshot | None = None) -> None:
        self.window_seconds = config.window_days * SECONDS_PER_DAY
        self.lag_seconds = config.min_lag_hours * SECONDS_PER_HOUR
        self.window_queue: deque[tuple[int, HostPair, UserHostPair | None]] = deque()
        self.lag_queue: deque[tuple[int, HostPair, UserHostPair | None]] = deque()
        self.src_counts: Counter[HostPair] = Counter()
        self.user_counts: Counter[UserHostPair] = Counter()
        self.global_src_seen: set[HostPair] = set()
        self.global_user_seen: set[UserHostPair] = set()

        if snapshot is not None:
            for entry in snapshot.window_entries:
                _ts, src_pair, user_pair = entry
                self.window_queue.append(entry)
                self.src_counts[src_pair] += 1
                if user_pair is not None:
                    self.user_counts[user_pair] += 1
            for entry in snapshot.lag_entries:
                self.lag_queue.append(entry)
            self.global_src_seen.update(snapshot.global_src_seen)
            self.global_user_seen.update(snapshot.global_user_seen)

    def advance_to(self, current_time_s: int) -> None:
        """Promote lag-eligible observations into window and global history, then evict expired."""
        eligible_upper_exclusive = current_time_s - self.lag_seconds
        while self.lag_queue and self.lag_queue[0][0] < eligible_upper_exclusive:
            entry = self.lag_queue.popleft()
            self.window_queue.append(entry)
            _, src_pair, user_pair = entry
            self.src_counts[src_pair] += 1
            self.global_src_seen.add(src_pair)
            if user_pair is not None:
                self.user_counts[user_pair] += 1
                self.global_user_seen.add(user_pair)

        # Lower boundary is inclusive: [eligible_upper_exclusive - window_seconds, eligible_upper_exclusive)
        # Expiration removes observations from rolling counts only, never from global history.
        window_lower_inclusive = eligible_upper_exclusive - self.window_seconds
        while self.window_queue and self.window_queue[0][0] < window_lower_inclusive:
            _, src_pair, user_pair = self.window_queue.popleft()
            self.src_counts[src_pair] -= 1
            if self.src_counts[src_pair] <= 0:
                del self.src_counts[src_pair]
            if user_pair is not None:
                self.user_counts[user_pair] -= 1
                if self.user_counts[user_pair] <= 0:
                    del self.user_counts[user_pair]

    def record_group(self, group: Sequence[EligibleEvent]) -> None:
        """Record a completed timestamp group; defer global history until lag eligibility when lag > 0."""
        for ev in group:
            src_pair: HostPair = (ev.src_host_id, ev.dst_host_id)
            user_pair: UserHostPair | None = (
                (ev.user_id, ev.dst_host_id) if ev.user_id is not None else None
            )
            entry = (ev.event_time_s, src_pair, user_pair)
            if self.lag_seconds > 0:
                self.lag_queue.append(entry)
            else:
                self.window_queue.append(entry)
                self.src_counts[src_pair] += 1
                self.global_src_seen.add(src_pair)
                if user_pair is not None:
                    self.user_counts[user_pair] += 1
                    self.global_user_seen.add(user_pair)

    def to_snapshot(self) -> RollingWindowSnapshot:
        return RollingWindowSnapshot(
            window_entries=tuple(self.window_queue),
            lag_entries=tuple(self.lag_queue),
            global_src_seen=frozenset(self.global_src_seen),
            global_user_seen=frozenset(self.global_user_seen),
        )


def _group_by_timestamp(events: Sequence[EligibleEvent]) -> list[tuple[int, list[EligibleEvent]]]:
    ordered = sorted(events, key=lambda ev: (ev.event_time_s, ev.event_id))
    grouped: dict[int, list[EligibleEvent]] = defaultdict(list)
    for ev in ordered:
        grouped[ev.event_time_s].append(ev)
    return sorted(grouped.items(), key=lambda item: item[0])


def _rolling_pair_score(
    *,
    window_prior_count: int,
    globally_seen: bool,
    config: RollingRarityConfig,
) -> tuple[float, bool, bool, float]:
    window_first_seen = window_prior_count == 0
    global_first_seen = not globally_seen
    is_first = window_first_seen if config.first_seen_mode == "window" else global_first_seen
    first_seen_score = 1.0 if is_first else 0.0
    freq_score = 1.0 / (1.0 + math.log1p(window_prior_count / config.freq_smoothing))
    w_first = config.first_seen_weight
    combined = w_first * first_seen_score + (1.0 - w_first) * freq_score
    return combined, window_first_seen, global_first_seen, freq_score


def _score_event_against_state(
    event: EligibleEvent,
    state: _RollingState,
    config: RollingRarityConfig,
) -> tuple[float, str]:
    src_pair: HostPair = (event.src_host_id, event.dst_host_id)
    src_prior = state.src_counts.get(src_pair, 0)
    src_score, src_win_first, src_glob_first, _ = _rolling_pair_score(
        window_prior_count=src_prior,
        globally_seen=(src_pair in state.global_src_seen),
        config=config,
    )

    pair_scores = [src_score]
    if event.user_id is not None:
        user_pair: UserHostPair = (event.user_id, event.dst_host_id)
        user_prior = state.user_counts.get(user_pair, 0)
        user_score, user_win_first, user_glob_first, _ = _rolling_pair_score(
            window_prior_count=user_prior,
            globally_seen=(user_pair in state.global_user_seen),
            config=config,
        )
        pair_scores.append(user_score)
        user_payload: dict[str, object] = {
            "present": True,
            "window_first_seen": user_win_first,
            "global_first_seen": user_glob_first,
            "window_prior_count": user_prior,
            "score": round(user_score, 6),
        }
    else:
        user_payload = {
            "present": False,
            "window_first_seen": None,
            "global_first_seen": None,
            "window_prior_count": None,
            "score": None,
        }

    raw_score = sum(pair_scores) / len(pair_scores)
    reasons = {
        "detector": "rarity_rolling",
        "baseline_mode": config.baseline_mode,
        "window_days": config.window_days,
        "min_lag_hours": config.min_lag_hours,
        "first_seen_mode": config.first_seen_mode,
        "src_dst": {
            "window_first_seen": src_win_first,
            "global_first_seen": src_glob_first,
            "window_prior_count": src_prior,
            "score": round(src_score, 6),
        },
        "user_dst": user_payload,
    }
    return raw_score, json.dumps(reasons, sort_keys=True, separators=(",", ":"))


class RollingRarityDetector:
    """Rolling-window first-seen and frequency rarity detector with strict < t semantics."""

    def fit(
        self,
        events: Sequence[EligibleEvent],
        config: RollingRarityConfig,
        seed: int,
    ) -> RollingRarityArtifact:
        """Fit rolling baseline state from training-window eligible events."""
        state = _RollingState(config)
        groups = _group_by_timestamp(events)
        if groups:
            max_ts = groups[-1][0]
            for ts, group in groups:
                state.advance_to(ts)
                state.record_group(group)
            # Evict observations already expired by the end of training
            state.advance_to(max_ts + 1)

        return RollingRarityArtifact(
            config=config,
            seed=seed,
            snapshot=state.to_snapshot(),
            calibration=None,
        )

    def calibrate(
        self,
        artifact: RollingRarityArtifact,
        calibration_events: Sequence[EligibleEvent],
    ) -> tuple[RollingRarityArtifact, list[ScoreRecord]]:
        """Score calibration events with rolling expiration and freeze calibration stats."""
        state = _RollingState(artifact.config, artifact.snapshot)
        raw_records: list[tuple[EligibleEvent, float, str]] = []

        for ts, group in _group_by_timestamp(calibration_events):
            state.advance_to(ts)
            for ev in group:
                raw_score, reasons_json = _score_event_against_state(ev, state, artifact.config)
                raw_records.append((ev, raw_score, reasons_json))
            state.record_group(group)

        raw_values = [rec[1] for rec in raw_records]
        if raw_values:
            mean = sum(raw_values) / len(raw_values)
            variance = sum((val - mean) ** 2 for val in raw_values) / len(raw_values)
            frozen_stats = FrozenCalibrationStats(
                mean=mean,
                std=math.sqrt(variance),
                sorted_raw_scores=tuple(sorted(raw_values)),
            )
        else:
            frozen_stats = FrozenCalibrationStats(mean=0.0, std=0.0, sorted_raw_scores=())

        calib_scores = [
            ScoreRecord(
                event_id=ev.event_id,
                event_time_s=ev.event_time_s,
                raw_score=raw_score,
                z_score=z_score,
                percentile=percentile,
                reasons_json=reasons_json,
            )
            for ev, raw_score, reasons_json in raw_records
            for z_score, percentile in [_compute_z_and_percentile(raw_score, frozen_stats)]
        ]

        calibrated = RollingRarityArtifact(
            config=artifact.config,
            seed=artifact.seed,
            snapshot=state.to_snapshot(),
            calibration=frozen_stats,
        )
        return calibrated, calib_scores

    def score(
        self,
        artifact: RollingRarityArtifact,
        events: Sequence[EligibleEvent],
    ) -> list[ScoreRecord]:
        """Score events using rolling window and frozen calibration stats without mutating artifact."""
        state = _RollingState(artifact.config, artifact.snapshot)
        scores: list[ScoreRecord] = []

        for ts, group in _group_by_timestamp(events):
            state.advance_to(ts)
            for ev in group:
                raw_score, reasons_json = _score_event_against_state(ev, state, artifact.config)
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
            state.record_group(group)

        return scores
