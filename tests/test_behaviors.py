from __future__ import annotations

import unittest

from park_anomaly.analysis import BehaviorEngine
from park_anomaly.config import BehaviorThresholds, CameraConfig, ZoneConfig
from park_anomaly.domain import BehaviorLabel, BoundingBox, Point, TargetObservation


def observation(timestamp: float, x: float, y: float = 0.5) -> TargetObservation:
    return TargetObservation(
        target_id="person_1",
        timestamp=timestamp,
        bbox=BoundingBox(max(0.0, x - 0.03), 0.2, min(1.0, x + 0.03), y),
        foot=Point(x, y),
        confidence=0.9,
        action="移动" if timestamp % 10 else "转向",
    )


class BehaviorEngineTests(unittest.TestCase):
    def test_boundary_requires_duration_and_three_observations(self) -> None:
        camera = CameraConfig(
            "test",
            (
                ZoneConfig(
                    "forbidden",
                    "polygon",
                    ((0.6, 0), (1, 0), (1, 1), (0.6, 1)),
                    (BehaviorLabel.BOUNDARY_CROSSING.value,),
                ),
            ),
        )
        engine = BehaviorEngine(BehaviorThresholds(), camera, 1.0)
        self.assertEqual(engine.update([observation(0, 0.5)]), ())
        self.assertEqual(engine.update([observation(1, 0.7)]), ())
        self.assertEqual(engine.update([observation(2, 0.71)]), ())
        events = engine.update([observation(3, 0.72)])
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].label, BehaviorLabel.BOUNDARY_CROSSING)
        self.assertEqual(events[0].start_s, 1)

    def test_boundary_jitter_does_not_trigger(self) -> None:
        camera = CameraConfig(
            "test",
            (
                ZoneConfig(
                    "forbidden",
                    "polygon",
                    ((0.6, 0), (1, 0), (1, 1), (0.6, 1)),
                    (BehaviorLabel.BOUNDARY_CROSSING.value,),
                ),
            ),
        )
        engine = BehaviorEngine(BehaviorThresholds(), camera, 0.5)
        events = []
        for timestamp, x in [(0, 0.59), (0.5, 0.61), (1, 0.59), (1.5, 0.61), (2, 0.59)]:
            events.extend(engine.update([observation(timestamp, x)]))
        self.assertEqual(events, [])

    def test_loitering_requires_repeated_movement(self) -> None:
        camera = CameraConfig(
            "test",
            (
                ZoneConfig(
                    "area",
                    "polygon",
                    ((0, 0), (1, 0), (1, 1), (0, 1)),
                    (BehaviorLabel.LOITERING.value,),
                ),
            ),
        )
        engine = BehaviorEngine(BehaviorThresholds(), camera, 1.0)
        events = []
        for timestamp in range(61):
            x = 0.3 if (timestamp // 10) % 2 == 0 else 0.7
            events.extend(engine.update([observation(float(timestamp), x)]))
        self.assertEqual([event.label for event in events], [BehaviorLabel.LOITERING])

    def test_stay_requires_long_low_motion_window(self) -> None:
        camera = CameraConfig(
            "test",
            (
                ZoneConfig(
                    "equipment",
                    "polygon",
                    ((0, 0), (1, 0), (1, 1), (0, 1)),
                    (BehaviorLabel.PROLONGED_STAY.value,),
                ),
            ),
        )
        engine = BehaviorEngine(BehaviorThresholds(), camera, 1.0)
        events = []
        for timestamp in range(121):
            x = 0.5 + (0.002 if timestamp % 2 else 0.0)
            events.extend(engine.update([observation(float(timestamp), x)]))
        self.assertEqual([event.label for event in events], [BehaviorLabel.PROLONGED_STAY])

    def test_snapshot_round_trip_preserves_candidate(self) -> None:
        camera = CameraConfig(
            "test",
            (
                ZoneConfig(
                    "forbidden",
                    "polygon",
                    ((0.6, 0), (1, 0), (1, 1), (0.6, 1)),
                    (BehaviorLabel.BOUNDARY_CROSSING.value,),
                ),
            ),
        )
        engine = BehaviorEngine(BehaviorThresholds(), camera, 1.0)
        engine.update([observation(0, 0.5)])
        engine.update([observation(1, 0.7)])
        restored = BehaviorEngine(BehaviorThresholds(), camera, 1.0)
        restored.restore(engine.snapshot())
        restored.update([observation(2, 0.7)])
        events = restored.update([observation(3, 0.7)])
        self.assertEqual(len(events), 1)

    def test_preclassified_short_clip_selects_visible_target(self) -> None:
        camera = CameraConfig(
            "test",
            (
                ZoneConfig(
                    "all",
                    "polygon",
                    ((0, 0), (1, 0), (1, 1), (0, 1)),
                    (BehaviorLabel.LOITERING.value,),
                ),
            ),
        )
        engine = BehaviorEngine(BehaviorThresholds(), camera, 1.0)
        for timestamp in range(15):
            engine.update([observation(float(timestamp), 0.2 + timestamp * 0.02)])
        event = engine.build_preclassified_event(BehaviorLabel.LOITERING, 15.0)
        self.assertIsNotNone(event)
        assert event is not None
        self.assertEqual(event.label, BehaviorLabel.LOITERING)
        self.assertEqual(event.label_source, "parent_directory")
        self.assertEqual(event.end_s, 15.0)


if __name__ == "__main__":
    unittest.main()
