from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from park_anomaly.domain import BehaviorLabel, Evidence, Event
from park_anomaly.output import JsonlSink, build_sharegpt_record
from park_anomaly.quality import validate_dataset


class OutputQualityTests(unittest.TestCase):
    def test_sharegpt_round_trip_passes_quality_checks(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sink = JsonlSink(root)
            clip = sink.clips / "evt_test.mp4"
            clip.write_bytes(b"test-media")
            event = Event(
                event_id="local",
                label=BehaviorLabel.BOUNDARY_CROSSING,
                target_id="person_1",
                target_type="person",
                target_description="画面左侧穿深色上衣的人员",
                zone_id="forbidden",
                start_s=2.0,
                end_s=4.0,
                confidence=0.9,
                reasoning_summary="目标进入禁区并持续达到确认阈值。",
                evidence=(Evidence(2.0, "进入禁区"), Evidence(4.0, "连续确认")),
                thresholds={"duration_s": 2, "min_observations": 3},
            )
            record = build_sharegpt_record(
                stable_id="evt_test",
                event=event,
                clip_relative_path="clips/evt_test.mp4",
                source_sha256="a" * 64,
                source_video_name="source.mp4",
                camera_id="camera_test",
                clip_start_s=0.0,
                clip_end_s=6.0,
                trace_ids=["req_test"],
                config_fingerprint="b" * 64,
                prompt_version="test",
            )
            sink.write_event(record, clip)
            outputs = sink.materialize()
            report = validate_dataset(root, validate_media=False)
            answer = record["conversations"][1]["value"]
            self.assertIn("画面左侧穿深色上衣的人员", answer)
            self.assertIn("越界", answer)
            self.assertEqual(len(outputs), 3)
            self.assertEqual(report.total, 1)
            self.assertEqual(report.failed, 0)
            self.assertEqual(report.route_counts["boundary_crossing"], 1)
            dataset_info = json.loads((root / "dataset_info.json").read_text("utf-8"))
            routed_files = {item["file_name"] for item in dataset_info.values()}
            self.assertEqual(
                routed_files,
                {
                    "boundary_crossing_sharegpt.jsonl",
                    "loitering_sharegpt.jsonl",
                    "prolonged_stay_sharegpt.jsonl",
                },
            )
            self.assertTrue((root / "quality_report.json").is_file())


if __name__ == "__main__":
    unittest.main()
