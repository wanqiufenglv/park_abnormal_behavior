from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from park_anomaly.config import (
    CameraConfig,
    FallbackConfig,
    PipelineConfig,
    VlmPoolConfig,
    ZoneConfig,
    load_config,
)
from park_anomaly.domain import BehaviorLabel, FramePacket, VideoInfo
from park_anomaly.model_pool import MockAdapter, VlmPool
from park_anomaly.pipeline import AnalysisPipeline, CheckpointStore


class PipelineSmokeTests(unittest.IsolatedAsyncioTestCase):
    async def test_stream_checkpoint_clip_output_and_validate_boundary(self) -> None:
        base = load_config(Path("configs/default.yaml"))
        provider = base.vlm_pool.providers[0]
        pool_config = VlmPoolConfig(
            "least_busy_weighted_fallback",
            FallbackConfig(True, 1, 300),
            (provider,),
        )
        camera = CameraConfig(
            "smoke",
            (
                ZoneConfig(
                    "forbidden",
                    "polygon",
                    ((0.6, 0), (1, 0), (1, 1), (0.6, 1)),
                    (BehaviorLabel.BOUNDARY_CROSSING.value,),
                ),
            ),
        )
        config = replace(
            base,
            vlm_pool=pool_config,
            cameras=(camera,),
            pipeline=PipelineConfig(video_workers=1, queue_size=2),
        )

        def response(x: float) -> dict[str, object]:
            return {
                "observations": [
                    {
                        "target_id": "person_1",
                        "bbox": [x * 1000 - 50, 200, x * 1000 + 50, 600],
                        "foot_point": [x * 1000, 600],
                        "confidence": 0.95,
                        "visible": True,
                        "action": "行走",
                    }
                ]
            }

        adapter = MockAdapter(
            provider,
            [response(0.5), response(0.7), response(0.72), response(0.74)],
        )
        pool = VlmPool(pool_config, {provider.name: adapter})
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.mp4"
            source.write_bytes(b"fixture-video")
            output = root / "output"
            checkpoint = CheckpointStore(output / "checkpoint.sqlite")
            frames = [
                FramePacket("video", source, index, float(index), 32, 32, b"jpeg")
                for index in range(4)
            ]

            def fake_extract(
                source_path: Path,
                destination: Path,
                start: float,
                end: float,
                info: VideoInfo,
                clip_config: object,
            ) -> Path:
                del source_path, start, end, info, clip_config
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(b"clip")
                return destination

            try:
                pipeline = AnalysisPipeline(config, camera, pool, output, checkpoint)
                with (
                    patch(
                        "park_anomaly.pipeline.probe_video",
                        return_value=VideoInfo(source, 4.0, 32, 32, 1.0, 4),
                    ),
                    patch("park_anomaly.pipeline.quick_input_fingerprint", return_value="input"),
                    patch("park_anomaly.pipeline.sha256_file", return_value="c" * 64),
                    patch("park_anomaly.pipeline.stream_frames", return_value=iter(frames)),
                    patch("park_anomaly.pipeline.extract_clip", side_effect=fake_extract),
                ):
                    summary = await pipeline.run(source)
                self.assertEqual(summary.completed, 1)
                self.assertEqual(summary.events, 1)
                routed = output / "boundary_crossing_sharegpt.jsonl"
                record = json.loads(routed.read_text("utf-8"))
                answer = record["conversations"][1]["value"]
                self.assertEqual(record["label"], BehaviorLabel.BOUNDARY_CROSSING.value)
                self.assertIn("异常对象", answer)
                self.assertIn("越界", answer)
                self.assertTrue((output / "loitering_sharegpt.jsonl").is_file())
                self.assertTrue((output / "prolonged_stay_sharegpt.jsonl").is_file())
                self.assertTrue((output / "checkpoint.sqlite").is_file())
            finally:
                checkpoint.close()
                await pool.close()


if __name__ == "__main__":
    unittest.main()
