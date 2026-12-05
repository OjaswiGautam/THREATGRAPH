import random

from treatgraph.detect.base import EligibleEvent
from treatgraph.detect.rarity import RarityDetector, load_rarity_config


def test_shuffling_future_events_does_not_change_past_scores():
    """
    Leakage canary (Review Rec 4):
    Perturb or shuffle events with timestamp >= T and assert that all scores
    for events with timestamp < T remain bit-for-bit identical.
    """
    rcfg = load_rarity_config()
    det = RarityDetector()
    fitted = det.fit(
        [EligibleEvent("tr1", 10, "C1", "C2", "U1")],
        rcfg,
        seed=42,
    )
    calibrated, _ = det.calibrate(
        fitted,
        [EligibleEvent("cal1", 604800, "C1", "C2", "U1")],
    )

    past = [
        EligibleEvent("e1", 1209600, "C1", "C2", "U1"),
        EligibleEvent("e2", 1209605, "C3", "C4", "U2"),
    ]
    future_a = [
        EligibleEvent("f1", 1209700, "C1", "C2", "U1"),
        EligibleEvent("f2", 1209800, "C9", "C10", "U9"),
    ]
    future_b = list(reversed(future_a)) + [
        EligibleEvent("f3", 1209900, "C3", "C4", "U2"),
    ]
    random.Random(99).shuffle(future_b)

    scores_a = [s for s in det.score(calibrated, [*past, *future_a]) if s.event_time_s < 1209700]
    scores_b = [s for s in det.score(calibrated, [*past, *future_b]) if s.event_time_s < 1209700]
    assert scores_a == scores_b
