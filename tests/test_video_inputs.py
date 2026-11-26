from __future__ import annotations

import unittest

from park_anomaly.domain import TargetObservation
from park_anomaly.video import is_live_source, iter_video_paths, safe_source_name


class VideoInputTests(unittest.TestCase):
    def test_usb_camera_index_is_supported(self) -> None:
        self.assertEqual(list(iter_video_paths("0")), [0])
        self.assertTrue(is_live_source(0))
        self.assertEqual(safe_source_name(0), "camera_0")

    def test_network_camera_url_is_supported_and_sanitized(self) -> None:
        source = "rtsp://user:password@camera.example:8554/live?token=secret"
        self.assertEqual(list(iter_video_paths(source)), [source])
        safe = safe_source_name(source)
        self.assertEqual(safe, "rtsp://camera.example:8554/live")
        self.assertNotIn("password", safe)
        self.assertNotIn("token", safe)

    def test_qwen_bbox_is_converted_from_1000_scale(self) -> None:
        observation = TargetObservation.from_mapping(
            {
                "target_id": "person_1",
                "object_type": "person",
                "description": "画面左侧人员",
                "bbox": [100, 200, 300, 800],
                "foot_point": [200, 800],
                "confidence": 0.9,
            },
            1.0,
        )
        self.assertAlmostEqual(observation.bbox.x1, 0.1)
        self.assertAlmostEqual(observation.bbox.y2, 0.8)
        self.assertAlmostEqual(observation.location.x, 0.2)

    def test_qwen_bbox_out_of_range_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            TargetObservation.from_mapping(
                {
                    "target_id": "person_1",
                    "bbox": [0, 0, 1200, 800],
                    "confidence": 0.9,
                },
                1.0,
            )


if __name__ == "__main__":
    unittest.main()
