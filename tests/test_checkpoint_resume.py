from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from park_anomaly.domain import FramePacket
from park_anomaly.pipeline import CheckpointConflict, CheckpointStore


class CheckpointTests(unittest.TestCase):
    def test_state_survives_reopen_and_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.sqlite"
            source = Path(directory) / "video.mp4"
            source.write_bytes(b"video")
            store = CheckpointStore(path)
            initial = store.open_video("video", source, "input", "config")
            self.assertEqual(initial.last_pts, -1)
            frame = FramePacket("video", source, 1, 2.5, 10, 10, b"jpeg")
            store.save_progress("video", frame, {"candidate": {"hits": 2}})
            store.close()
            reopened = CheckpointStore(path)
            try:
                state = reopened.open_video("video", source, "input", "config")
                self.assertEqual(state.last_pts, 2.5)
                self.assertEqual(state.engine_state["candidate"]["hits"], 2)
                reopened.save_progress("video", frame, state.engine_state)
            finally:
                reopened.close()

    def test_changed_configuration_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.sqlite"
            source = Path(directory) / "video.mp4"
            store = CheckpointStore(path)
            try:
                store.open_video("video", source, "input", "old")
                with self.assertRaises(CheckpointConflict):
                    store.open_video("video", source, "input", "new")
            finally:
                store.close()

    def test_empty_completed_run_preserves_state_for_config_backfill(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.sqlite"
            source = Path(directory) / "video.mp4"
            store = CheckpointStore(path)
            try:
                store.open_video("video", source, "input", "old")
                frame = FramePacket("video", source, 1, 2.5, 10, 10, b"jpeg")
                store.save_progress("video", frame, {"track": {"hits": 2}})
                store.mark_complete("video", {"track": {"hits": 2}})
                resumed = store.open_video("video", source, "input", "new")
                self.assertEqual(resumed.last_pts, 2.5)
                self.assertEqual(resumed.status, "complete")
                self.assertEqual(resumed.engine_state["track"]["hits"], 2)
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
