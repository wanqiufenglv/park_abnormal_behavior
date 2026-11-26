"""Bounded concurrent pipeline and SQLite/WAL checkpoint coordination."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import sqlite3
import threading
import uuid
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator, Mapping

from park_anomaly.analysis import (
    BehaviorEngine,
    build_frame_prompt,
    label_from_parent,
    parse_observations,
)
from park_anomaly.compat import UTC
from park_anomaly.config import AppConfig, CameraConfig
from park_anomaly.domain import Event, FramePacket, ModelRequest
from park_anomaly.model_pool import VlmPool
from park_anomaly.observability import ProgressMonitor, redact
from park_anomaly.output import JsonlSink, build_sharegpt_record, stable_event_id
from park_anomaly.video import (
    MediaSource,
    extract_clip,
    image_data_url,
    is_live_source,
    iter_video_paths,
    probe_video,
    quick_input_fingerprint,
    safe_source_name,
    sha256_file,
    stream_frames,
    write_sampled_clip,
)

LOGGER = logging.getLogger("park_anomaly.pipeline")
PROMPT_VERSION = "frame-observation-v1"


class CheckpointConflict(RuntimeError):
    """Raised when a resume checkpoint does not match current inputs or config."""


@dataclass(frozen=True, slots=True)
class ResumeState:
    last_pts: float
    engine_state: Mapping[str, Any]
    status: str


class CheckpointStore:
    """Transactional WAL-backed progress, event and model-call store."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._connection = sqlite3.connect(path, check_same_thread=False)
        self._connection.execute("PRAGMA journal_mode=WAL")
        self._connection.execute("PRAGMA synchronous=FULL")
        self._lock = threading.Lock()
        self._initialize()

    def _initialize(self) -> None:
        with self._connection:
            self._connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS videos (
                    video_id TEXT PRIMARY KEY,
                    source_path TEXT NOT NULL,
                    input_fingerprint TEXT NOT NULL,
                    config_fingerprint TEXT NOT NULL,
                    last_pts REAL NOT NULL DEFAULT -1,
                    state_json TEXT NOT NULL DEFAULT '{}',
                    status TEXT NOT NULL DEFAULT 'pending',
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    video_id TEXT NOT NULL,
                    pts REAL NOT NULL,
                    sequence INTEGER NOT NULL,
                    committed_at TEXT NOT NULL,
                    PRIMARY KEY (video_id, pts)
                );
                CREATE TABLE IF NOT EXISTS events (
                    event_id TEXT PRIMARY KEY,
                    video_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS model_calls (
                    trace_id TEXT PRIMARY KEY,
                    video_id TEXT NOT NULL,
                    pts REAL NOT NULL,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    attempts INTEGER NOT NULL,
                    latency REAL NOT NULL,
                    status TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS output_commits (
                    event_id TEXT PRIMARY KEY,
                    segment_path TEXT NOT NULL,
                    committed_at TEXT NOT NULL
                );
                """
            )

    def open_video(
        self,
        video_id: str,
        source_path: MediaSource,
        input_fingerprint: str,
        config_fingerprint: str,
    ) -> ResumeState:
        """Register a video or return compatible checkpoint state."""
        now = datetime.now(UTC).isoformat()
        with self._lock, self._connection:
            row = self._connection.execute(
                "SELECT input_fingerprint, config_fingerprint, last_pts, state_json, status "
                "FROM videos WHERE video_id = ?",
                (video_id,),
            ).fetchone()
            if row is None:
                self._connection.execute(
                    "INSERT INTO videos(video_id, source_path, input_fingerprint, "
                    "config_fingerprint, updated_at) VALUES (?, ?, ?, ?, ?)",
                    (video_id, str(source_path), input_fingerprint, config_fingerprint, now),
                )
                return ResumeState(-1.0, {}, "pending")
            if row[0] != input_fingerprint or row[1] != config_fingerprint:
                event_count = int(
                    self._connection.execute(
                        "SELECT COUNT(*) FROM events WHERE video_id = ?", (video_id,)
                    ).fetchone()[0]
                )
                if str(row[4]) == "complete" and event_count == 0:
                    self._connection.execute(
                        "UPDATE videos SET source_path = ?, input_fingerprint = ?, "
                        "config_fingerprint = ?, updated_at = ? WHERE video_id = ?",
                        (
                            str(source_path),
                            input_fingerprint,
                            config_fingerprint,
                            now,
                            video_id,
                        ),
                    )
                    return ResumeState(float(row[2]), json.loads(row[3]), "complete")
                raise CheckpointConflict(
                    "checkpoint fingerprint differs from the input or current configuration"
                )
            return ResumeState(float(row[2]), json.loads(row[3]), str(row[4]))

    def event_count(self, video_id: str) -> int:
        """Return the number of committed events for a source video."""
        with self._lock:
            row = self._connection.execute(
                "SELECT COUNT(*) FROM events WHERE video_id = ?", (video_id,)
            ).fetchone()
        return int(row[0])

    def save_progress(
        self,
        video_id: str,
        frame: FramePacket,
        engine_state: Mapping[str, Any],
    ) -> None:
        """Atomically commit the ordered frame boundary and temporal state."""
        now = datetime.now(UTC).isoformat()
        state_json = json.dumps(engine_state, ensure_ascii=False, separators=(",", ":"))
        with self._lock, self._connection:
            self._connection.execute(
                "INSERT OR IGNORE INTO chunks(video_id, pts, sequence, committed_at) "
                "VALUES (?, ?, ?, ?)",
                (video_id, frame.pts_seconds, frame.sequence, now),
            )
            self._connection.execute(
                "UPDATE videos SET last_pts = ?, state_json = ?, status = 'running', "
                "updated_at = ? WHERE video_id = ?",
                (frame.pts_seconds, state_json, now, video_id),
            )

    def record_model_call(
        self, video_id: str, pts: float, trace_id: str, response: Any
    ) -> None:
        with self._lock, self._connection:
            self._connection.execute(
                "INSERT OR REPLACE INTO model_calls VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    trace_id,
                    video_id,
                    pts,
                    response.provider,
                    response.model,
                    response.attempts,
                    response.latency_seconds,
                    "success",
                ),
            )

    def record_event(
        self, video_id: str, stable_id: str, event: Event, segment_path: Path
    ) -> None:
        now = datetime.now(UTC).isoformat()
        with self._lock, self._connection:
            self._connection.execute(
                "INSERT OR IGNORE INTO events VALUES (?, ?, ?, ?)",
                (
                    stable_id,
                    video_id,
                    json.dumps(event.to_dict(), ensure_ascii=False, separators=(",", ":")),
                    now,
                ),
            )
            self._connection.execute(
                "INSERT OR REPLACE INTO output_commits VALUES (?, ?, ?)",
                (stable_id, str(segment_path), now),
            )

    def mark_complete(self, video_id: str, engine_state: Mapping[str, Any]) -> None:
        with self._lock, self._connection:
            self._connection.execute(
                "UPDATE videos SET status = 'complete', state_json = ?, updated_at = ? "
                "WHERE video_id = ?",
                (
                    json.dumps(engine_state, ensure_ascii=False, separators=(",", ":")),
                    datetime.now(UTC).isoformat(),
                    video_id,
                ),
            )

    def close(self) -> None:
        with self._lock:
            self._connection.close()


@dataclass(frozen=True, slots=True)
class RunSummary:
    discovered: int
    completed: int
    skipped: int
    failed: int
    events: int
    frames: int
    output_jsonl_files: Mapping[str, str]


class AnalysisPipeline:
    """Stream videos through VLM observation and deterministic event analysis."""

    def __init__(
        self,
        config: AppConfig,
        camera: CameraConfig,
        pool: VlmPool,
        output_root: Path,
        checkpoint: CheckpointStore,
    ) -> None:
        self.config = config
        self.camera = camera
        self.pool = pool
        self.sink = JsonlSink(output_root)
        self.checkpoint = checkpoint
        self.monitor = ProgressMonitor()
        self._run_id = uuid.uuid4().hex

    async def run(
        self, source: Path | str, max_duration_seconds: float | None = None
    ) -> RunSummary:
        """Run a bounded producer/worker topology across lazily discovered videos."""
        queue: asyncio.Queue[MediaSource | None] = asyncio.Queue(
            maxsize=self.config.pipeline.queue_size
        )
        worker_count = self.config.pipeline.video_workers

        async def produce() -> None:
            for path in iter_video_paths(source):
                await queue.put(path)
                self.monitor.increment("discovered")
            for _ in range(worker_count):
                await queue.put(None)

        async def consume(worker_id: int) -> None:
            while True:
                path = await queue.get()
                try:
                    if path is None:
                        return
                    outcome = await self._process_video(path, max_duration_seconds)
                    self.monitor.increment(outcome)
                except Exception as exc:
                    self.monitor.increment("failed")
                    safe_error = str(redact(str(exc)))
                    self.sink.write_failure(
                        {
                            "source_path": safe_source_name(path) if path is not None else None,
                            "error_type": type(exc).__name__,
                            "message": safe_error,
                            "worker_id": worker_id,
                            "created_at": datetime.now(UTC).isoformat(),
                        }
                    )
                    LOGGER.error(
                        "video processing failed",
                        extra={
                            "event": {
                                "source": safe_source_name(path),
                                "error": safe_error,
                            }
                        },
                    )
                finally:
                    queue.task_done()

        async def report_progress(stop: asyncio.Event) -> None:
            while not stop.is_set():
                try:
                    await asyncio.wait_for(stop.wait(), timeout=10.0)
                except (asyncio.TimeoutError, TimeoutError):
                    LOGGER.info(
                        "pipeline progress",
                        extra={
                            "event": {
                                **self.monitor.snapshot(),
                                "input_queue_depth": queue.qsize(),
                                "models": self.pool.status(),
                            }
                        },
                    )

        producer = asyncio.create_task(produce())
        workers = [asyncio.create_task(consume(index)) for index in range(worker_count)]
        stop_reporting = asyncio.Event()
        reporter = asyncio.create_task(report_progress(stop_reporting))
        try:
            await asyncio.gather(producer, *workers)
        finally:
            stop_reporting.set()
            await reporter
        output_files = self.sink.materialize()
        counts = self.monitor.snapshot()
        return RunSummary(
            discovered=int(counts.get("discovered", 0)),
            completed=int(counts.get("completed", 0)),
            skipped=int(counts.get("skipped", 0)),
            failed=int(counts.get("failed", 0)),
            events=int(counts.get("events", 0)),
            frames=int(counts.get("frames", 0)),
            output_jsonl_files={label: str(path) for label, path in output_files.items()},
        )

    async def _process_video(
        self, path: MediaSource, max_duration_seconds: float | None
    ) -> str:
        live = is_live_source(path)
        if live:
            info = await asyncio.to_thread(probe_video, path)
            identity = f"{safe_source_name(path)}|{self._run_id}"
            source_hash = hashlib.sha256(identity.encode()).hexdigest()
            input_fingerprint = source_hash
        else:
            file_path = Path(path)
            info, input_fingerprint, source_hash = await asyncio.gather(
                asyncio.to_thread(probe_video, file_path),
                asyncio.to_thread(quick_input_fingerprint, file_path),
                asyncio.to_thread(sha256_file, file_path),
            )
        video_id = source_hash[:24]
        resume = self.checkpoint.open_video(
            video_id, safe_source_name(path), input_fingerprint, self.config.fingerprint()
        )
        if resume.status == "complete":
            parent_label = (
                label_from_parent(Path(path))
                if self.config.pipeline.infer_label_from_parent and not live
                else None
            )
            if parent_label is not None and self.checkpoint.event_count(video_id) == 0:
                engine = BehaviorEngine(
                    self.config.thresholds,
                    self.camera,
                    expected_interval_seconds=1.0 / self.config.sampling.coarse_fps,
                )
                engine.restore(resume.engine_state)
                event = engine.build_preclassified_event(
                    parent_label, info.duration_seconds
                )
                if event is not None:
                    await self._commit_event(
                        path,
                        info,
                        source_hash,
                        video_id,
                        event,
                        [],
                        None,
                    )
                    self.monitor.increment("events")
                    return "completed"
            return "skipped"
        engine = BehaviorEngine(
            self.config.thresholds,
            self.camera,
            expected_interval_seconds=1.0 / self.config.sampling.coarse_fps,
        )
        if resume.engine_state:
            engine.restore(resume.engine_state)
        start = (
            0.0
            if live
            else max(0.0, resume.last_pts + 1.0 / self.config.sampling.coarse_fps)
        )
        iterator = stream_frames(
            path,
            video_id,
            self.config.sampling,
            start,
            max_duration_seconds if live else None,
        )
        context: deque[tuple[float, str]] = deque(
            maxlen=self.config.sampling.context_frames
        )
        live_horizon = max(
            self.config.thresholds.loitering_window_seconds,
            self.config.thresholds.stay_window_seconds,
        ) + self.config.clips.pre_roll_seconds
        live_buffer: deque[FramePacket] = deque(
            maxlen=max(1, int(live_horizon * self.config.sampling.coarse_fps) + 2)
        )
        previous_observations: list[Mapping[str, Any]] = []
        trace_ids: deque[str] = deque(maxlen=50)
        emitted_events = 0
        while (frame := await asyncio.to_thread(_next_or_none, iterator)) is not None:
            if live:
                live_buffer.append(frame)
            context.append((frame.pts_seconds, image_data_url(frame.jpeg_bytes)))
            request_id = f"req_{uuid.uuid4().hex}"
            request = ModelRequest(
                request_id=request_id,
                task_type="frame_observation",
                prompt=build_frame_prompt(
                    self.camera,
                    frame.pts_seconds,
                    tuple(item[0] for item in context),
                    previous_observations,
                ),
                images=tuple(item[1] for item in context),
                metadata={"video_id": video_id, "pts_seconds": frame.pts_seconds},
            )
            response = await self.pool.complete(request)
            self.checkpoint.record_model_call(
                video_id, frame.pts_seconds, request_id, response
            )
            trace_ids.append(request_id)
            observations = parse_observations(response.content, frame.pts_seconds)
            raw_previous = response.content.get("observations", [])
            previous_observations = [
                {
                    key: item[key]
                    for key in (
                        "target_id",
                        "object_type",
                        "description",
                        "bbox",
                        "foot_point",
                        "confidence",
                    )
                    if key in item
                }
                for item in raw_previous
                if isinstance(item, Mapping)
            ][:50]
            events = engine.update(observations)
            for event in events:
                await self._commit_event(
                    path,
                    info,
                    source_hash,
                    video_id,
                    event,
                    [request_id],
                    tuple(live_buffer) if live else None,
                )
                self.monitor.increment("events")
                emitted_events += 1
            self.checkpoint.save_progress(video_id, frame, engine.snapshot())
            self.monitor.increment("frames")
        parent_label = (
            label_from_parent(Path(path))
            if self.config.pipeline.infer_label_from_parent and not live
            else None
        )
        if emitted_events == 0 and parent_label is not None:
            event = engine.build_preclassified_event(parent_label, info.duration_seconds)
            if event is not None:
                await self._commit_event(
                    path,
                    info,
                    source_hash,
                    video_id,
                    event,
                    list(trace_ids),
                    None,
                )
                self.monitor.increment("events")
        self.checkpoint.mark_complete(video_id, engine.snapshot())
        LOGGER.info(
            "video complete",
            extra={
                "event": {"source": safe_source_name(path), "video_id": video_id}
            },
        )
        return "completed"

    async def _commit_event(
        self,
        source: MediaSource,
        info: Any,
        source_hash: str,
        video_id: str,
        event: Event,
        trace_ids: list[str],
        live_frames: tuple[FramePacket, ...] | None,
    ) -> None:
        stable_id = stable_event_id(source_hash, self.camera.camera_id, event)
        clip_start = max(0.0, event.start_s - self.config.clips.pre_roll_seconds)
        clip_end = (
            event.end_s
            if live_frames is not None
            else event.end_s + self.config.clips.post_roll_seconds
        )
        if info.duration_seconds > 0:
            clip_end = min(info.duration_seconds, clip_end)
        clip_path = self.sink.clips / f"{stable_id}.mp4"
        if not clip_path.exists():
            if live_frames is not None:
                await asyncio.to_thread(
                    write_sampled_clip,
                    live_frames,
                    clip_path,
                    clip_start,
                    clip_end,
                    self.config.sampling.coarse_fps,
                )
            else:
                await asyncio.to_thread(
                    extract_clip,
                    Path(source),
                    clip_path,
                    clip_start,
                    clip_end,
                    info,
                    self.config.clips,
                )
        record = build_sharegpt_record(
            stable_id=stable_id,
            event=event,
            clip_relative_path=clip_path.relative_to(self.sink.root).as_posix(),
            source_sha256=source_hash,
            source_video_name=safe_source_name(source),
            camera_id=self.camera.camera_id,
            clip_start_s=clip_start,
            clip_end_s=clip_end,
            trace_ids=trace_ids,
            config_fingerprint=self.config.fingerprint(),
            prompt_version=PROMPT_VERSION,
        )
        segment = self.sink.write_event(record, clip_path)
        self.checkpoint.record_event(video_id, stable_id, event, segment)
        if event.needs_review:
            self.sink.write_review(
                {"id": stable_id, "reason": "behavior_conflict", "event": event.to_dict()}
            )


def _next_or_none(iterator: Iterator[FramePacket]) -> FramePacket | None:
    try:
        return next(iterator)
    except StopIteration:
        return None
