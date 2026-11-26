"""Streaming video discovery, frame sampling, probing and clip extraction."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import shutil
import subprocess
import time
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from park_anomaly.config import ClipConfig, SamplingConfig
from park_anomaly.domain import FramePacket, VideoInfo

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
STREAM_SCHEMES = {"rtsp", "rtsps", "http", "https"}
MediaSource = Path | str | int


class VideoBackendUnavailable(RuntimeError):
    """Raised when neither FFmpeg nor OpenCV can perform a media operation."""


class VideoDecodeError(RuntimeError):
    """Raised when a video cannot be opened or decoded."""


def iter_video_paths(source: Path | str) -> Iterator[MediaSource]:
    """Yield files, manifests, USB camera indexes, or network camera URLs."""
    if isinstance(source, str):
        cleaned = source.strip()
        if cleaned.isdigit():
            yield int(cleaned)
            return
        if _is_stream_uri(cleaned):
            yield cleaned
            return
    source = Path(source).resolve()
    if source.is_file() and source.suffix.lower() in VIDEO_EXTENSIONS:
        yield source
        return
    if source.is_file():
        with source.open("r", encoding="utf-8") as handle:
            for raw_line in handle:
                line = raw_line.strip()
                if not line:
                    continue
                value: Any = line
                if line.startswith("{"):
                    value = json.loads(line).get("path", "")
                cleaned = str(value).strip()
                if cleaned.isdigit():
                    yield int(cleaned)
                    continue
                if _is_stream_uri(cleaned):
                    yield cleaned
                    continue
                path = Path(str(value))
                if not path.is_absolute():
                    path = source.parent / path
                if path.suffix.lower() in VIDEO_EXTENSIONS:
                    yield path.resolve()
        return
    if not source.is_dir():
        raise FileNotFoundError(source)
    for root, directories, filenames in os.walk(source):
        directories.sort()
        for filename in sorted(filenames):
            path = Path(root) / filename
            if path.suffix.lower() in VIDEO_EXTENSIONS:
                yield path.resolve()


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Hash a file without loading it into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def quick_input_fingerprint(path: Path) -> str:
    """Build a fast resume fingerprint from metadata and file edge samples."""
    stat = path.stat()
    digest = hashlib.sha256(f"{stat.st_size}:{stat.st_mtime_ns}".encode())
    sample_size = 1024 * 1024
    with path.open("rb") as handle:
        digest.update(handle.read(sample_size))
        if stat.st_size > sample_size:
            handle.seek(max(0, stat.st_size - sample_size))
            digest.update(handle.read(sample_size))
    return digest.hexdigest()


def probe_video(path: MediaSource) -> VideoInfo:
    """Inspect metadata with OpenCV first, falling back to ffprobe."""
    cv2 = _optional_cv2()
    if cv2 is not None:
        capture = cv2.VideoCapture(_capture_argument(path))
        try:
            if capture.isOpened():
                fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
                frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                live = is_live_source(path)
                duration = 0.0 if live else (frames / fps if fps > 0 else 0.0)
                return VideoInfo(
                    path=str(path) if live else path,
                    duration_seconds=duration,
                    width=int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0),
                    height=int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0),
                    fps=fps,
                    frame_count=None if live else (frames or None),
                )
        finally:
            capture.release()
    ffprobe = shutil.which("ffprobe")
    ffprobe_error = ""
    if ffprobe and not is_live_source(path):
        command = [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,avg_frame_rate,nb_frames:format=duration",
            "-of",
            "json",
            str(path),
        ]
        completed = subprocess.run(command, capture_output=True, text=True, check=False)
        if completed.returncode == 0:
            data = json.loads(completed.stdout)
            stream = data["streams"][0]
            numerator, denominator = str(stream.get("avg_frame_rate", "0/1")).split(
                "/", 1
            )
            fps = float(numerator) / max(float(denominator), 1.0)
            frame_count = stream.get("nb_frames")
            return VideoInfo(
                path=path,
                duration_seconds=float(data.get("format", {}).get("duration", 0.0)),
                width=int(stream["width"]),
                height=int(stream["height"]),
                fps=fps,
                frame_count=(
                    int(frame_count) if frame_count not in {None, "N/A"} else None
                ),
            )
        ffprobe_error = f"ffprobe exited with code {completed.returncode}"
    detail = f"; {ffprobe_error}" if ffprobe_error else ""
    raise VideoBackendUnavailable(
        "no working video backend; install opencv-python-headless or repair FFmpeg"
        f"{detail}"
    )


def stream_frames(
    path: MediaSource,
    video_id: str,
    sampling: SamplingConfig,
    start_seconds: float = 0.0,
    max_duration_seconds: float | None = None,
) -> Iterator[FramePacket]:
    """Decode and sample frames by media timestamps using bounded memory."""
    cv2 = _optional_cv2()
    if cv2 is None:
        raise VideoBackendUnavailable("frame decoding requires park-anomaly[video]")
    live = is_live_source(path)
    capture = cv2.VideoCapture(_capture_argument(path))
    if not capture.isOpened():
        capture.release()
        raise VideoDecodeError(f"cannot open video: {path}")
    if start_seconds > 0 and not live:
        capture.set(cv2.CAP_PROP_POS_MSEC, start_seconds * 1000.0)
    interval = 1.0 / sampling.coarse_fps
    next_sample = start_seconds
    sequence = 0
    last_pts = -1.0
    live_started = time.monotonic()
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            pts = (
                time.monotonic() - live_started
                if live
                else float(capture.get(cv2.CAP_PROP_POS_MSEC)) / 1000.0
            )
            if not live and pts <= 0 and capture.get(cv2.CAP_PROP_FPS) > 0:
                pts = float(capture.get(cv2.CAP_PROP_POS_FRAMES)) / float(
                    capture.get(cv2.CAP_PROP_FPS)
                )
            if max_duration_seconds is not None and pts >= max_duration_seconds:
                break
            pts = max(pts, last_pts)
            last_pts = pts
            if pts + 1e-6 < next_sample:
                continue
            height, width = frame.shape[:2]
            longest = max(width, height)
            if longest > sampling.max_image_side:
                scale = sampling.max_image_side / longest
                frame = cv2.resize(frame, (int(width * scale), int(height * scale)))
                height, width = frame.shape[:2]
            ok, encoded = cv2.imencode(
                ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), sampling.jpeg_quality]
            )
            if not ok:
                raise VideoDecodeError(f"failed to encode sampled frame at {pts:.3f}s")
            yield FramePacket(
                video_id=video_id,
                source_path=path,
                sequence=sequence,
                pts_seconds=pts,
                width=width,
                height=height,
                jpeg_bytes=encoded.tobytes(),
            )
            sequence += 1
            next_sample = pts + interval
    finally:
        capture.release()


def image_data_url(jpeg_bytes: bytes) -> str:
    """Encode a JPEG frame for OpenAI-compatible multimodal endpoints."""
    encoded = base64.b64encode(jpeg_bytes).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def is_live_source(source: MediaSource) -> bool:
    """Return whether a source represents a USB or network camera."""
    return isinstance(source, int) or (
        isinstance(source, str) and _is_stream_uri(source)
    )


def safe_source_name(source: MediaSource) -> str:
    """Create a trace name without URL credentials or query strings."""
    if isinstance(source, int):
        return f"camera_{source}"
    if isinstance(source, Path):
        return source.name
    parsed = urlsplit(source)
    host = parsed.hostname or "camera"
    port = f":{parsed.port}" if parsed.port else ""
    tail = Path(parsed.path).name
    suffix = f"/{tail}" if tail else ""
    return f"{parsed.scheme}://{host}{port}{suffix}"


def write_sampled_clip(
    frames: Sequence[FramePacket],
    destination: Path,
    start_seconds: float,
    end_seconds: float,
    fps: float,
) -> Path:
    """Write a camera evidence clip from a bounded sampled-frame buffer."""
    selected = [
        frame for frame in frames if start_seconds <= frame.pts_seconds <= end_seconds
    ]
    if not selected:
        raise VideoDecodeError("camera buffer has no frames for the event interval")
    cv2 = _optional_cv2()
    if cv2 is None:
        raise VideoBackendUnavailable("camera clip writing requires park-anomaly[video]")
    import numpy as np  # type: ignore[import-not-found,import-untyped]

    first = cv2.imdecode(
        np.frombuffer(selected[0].jpeg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR
    )
    if first is None:
        raise VideoDecodeError("cannot decode buffered camera frame")
    height, width = first.shape[:2]
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.stem}.partial{destination.suffix}")
    writer = cv2.VideoWriter(
        str(temporary),
        cv2.VideoWriter_fourcc(*"mp4v"),
        max(fps, 1.0),
        (width, height),
    )
    try:
        if not writer.isOpened():
            raise VideoDecodeError("OpenCV could not open the camera clip writer")
        for packet in selected:
            frame = cv2.imdecode(
                np.frombuffer(packet.jpeg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR
            )
            if frame is not None:
                writer.write(frame)
    finally:
        writer.release()
    if not temporary.exists() or temporary.stat().st_size == 0:
        temporary.unlink(missing_ok=True)
        raise VideoDecodeError("camera clip writer produced an empty file")
    os.replace(temporary, destination)
    return destination


def extract_clip(
    source: Path,
    destination: Path,
    start_seconds: float,
    end_seconds: float,
    info: VideoInfo,
    config: ClipConfig,
) -> Path:
    """Extract an accurate, decodable event clip without shell interpolation."""
    start = max(0.0, start_seconds)
    end = min(info.duration_seconds, end_seconds) if info.duration_seconds > 0 else end_seconds
    if end <= start:
        raise ValueError("clip end must be after start")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.stem}.partial{destination.suffix}")
    if start <= 0.05 and (
        info.duration_seconds <= 0 or end >= info.duration_seconds - 0.05
    ):
        shutil.copyfile(source, temporary)
        os.replace(temporary, destination)
        return destination
    if _optional_cv2() is not None:
        return _extract_clip_cv2(source, temporary, destination, start, end, info)
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        command = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            f"{start:.6f}",
            "-i",
            str(source),
            "-t",
            f"{end - start:.6f}",
            "-c:v",
            config.video_codec,
            "-preset",
            "veryfast",
            "-c:a",
            "aac",
            "-movflags",
            "+faststart",
            str(temporary),
        ]
        completed = subprocess.run(command, capture_output=True, text=True, check=False)
        if completed.returncode == 0:
            os.replace(temporary, destination)
            return destination
        temporary.unlink(missing_ok=True)
        detail = completed.stderr[-300:].strip()
        suffix = f": {detail}" if detail else f" (exit {completed.returncode})"
        raise VideoBackendUnavailable(
            "FFmpeg clip extraction failed and OpenCV is not installed" + suffix
        )
    raise VideoBackendUnavailable("partial clip extraction requires FFmpeg or OpenCV")


def _extract_clip_cv2(
    source: Path,
    temporary: Path,
    destination: Path,
    start: float,
    end: float,
    info: VideoInfo,
) -> Path:
    cv2 = _optional_cv2()
    if cv2 is None:
        raise VideoBackendUnavailable("partial clip extraction requires FFmpeg or OpenCV")
    capture = cv2.VideoCapture(str(source))
    capture.set(cv2.CAP_PROP_POS_MSEC, start * 1000.0)
    fps = info.fps if info.fps > 0 else 25.0
    writer = cv2.VideoWriter(
        str(temporary), cv2.VideoWriter_fourcc(*"mp4v"), fps, (info.width, info.height)
    )
    try:
        if not writer.isOpened():
            raise VideoDecodeError("OpenCV could not open the clip writer")
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            pts = float(capture.get(cv2.CAP_PROP_POS_MSEC)) / 1000.0
            if pts > end:
                break
            writer.write(frame)
    finally:
        capture.release()
        writer.release()
    if not temporary.exists() or temporary.stat().st_size == 0:
        temporary.unlink(missing_ok=True)
        raise VideoDecodeError("OpenCV produced an empty clip")
    os.replace(temporary, destination)
    return destination


def _optional_cv2() -> Any | None:
    try:
        import cv2  # type: ignore[import-not-found,import-untyped]
    except ImportError:
        return None
    return cv2


def _is_stream_uri(value: str) -> bool:
    return urlsplit(value).scheme.lower() in STREAM_SCHEMES


def _capture_argument(source: MediaSource) -> str | int:
    return source if isinstance(source, int) else str(source)
