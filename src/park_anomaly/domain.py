"""Core immutable domain models shared by the pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping

from park_anomaly.compat import StrEnum


class BehaviorLabel(StrEnum):
    BOUNDARY_CROSSING = "boundary_crossing"
    LOITERING = "loitering"
    PROLONGED_STAY = "prolonged_stay"

    @property
    def chinese(self) -> str:
        return {
            self.BOUNDARY_CROSSING: "越界",
            self.LOITERING: "徘徊",
            self.PROLONGED_STAY: "逗留",
        }[self]


class EventState(StrEnum):
    CANDIDATE = "candidate"
    CONFIRMED = "confirmed"
    ENDED = "ended"


@dataclass(frozen=True, slots=True)
class Point:
    x: float
    y: float

    def __post_init__(self) -> None:
        if not 0.0 <= self.x <= 1.0 or not 0.0 <= self.y <= 1.0:
            raise ValueError("points must use normalized coordinates")


@dataclass(frozen=True, slots=True)
class BoundingBox:
    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self) -> None:
        if not (0 <= self.x1 < self.x2 <= 1 and 0 <= self.y1 < self.y2 <= 1):
            raise ValueError("bounding boxes must be normalized and ordered")

    @property
    def foot_point(self) -> Point:
        return Point((self.x1 + self.x2) / 2.0, self.y2)


@dataclass(frozen=True, slots=True)
class FramePacket:
    video_id: str
    source_path: Path | str | int
    sequence: int
    pts_seconds: float
    width: int
    height: int
    jpeg_bytes: bytes = field(repr=False)


@dataclass(frozen=True, slots=True)
class TargetObservation:
    target_id: str
    timestamp: float
    bbox: BoundingBox
    confidence: float
    object_type: str = "person"
    description: str = ""
    action: str = ""
    visible: bool = True
    foot: Point | None = None

    @property
    def location(self) -> Point:
        return self.foot or self.bbox.foot_point

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any], timestamp: float) -> "TargetObservation":
        bbox_raw = value.get("bbox")
        if not isinstance(bbox_raw, (list, tuple)) or len(bbox_raw) != 4:
            raise ValueError("observation bbox must contain four Qwen3-VL coordinates")
        bbox_values = tuple(float(item) for item in bbox_raw)
        if any(item < 0 or item > 1000 for item in bbox_values):
            raise ValueError("Qwen3-VL bbox coordinates must be within 0..1000")
        foot_raw = value.get("foot_point")
        foot = None
        if isinstance(foot_raw, (list, tuple)) and len(foot_raw) == 2:
            foot_values = tuple(float(item) for item in foot_raw)
            if any(item < 0 or item > 1000 for item in foot_values):
                raise ValueError("Qwen3-VL foot_point coordinates must be within 0..1000")
            foot = Point(foot_values[0] / 1000.0, foot_values[1] / 1000.0)
        return cls(
            target_id=str(value["target_id"]),
            timestamp=timestamp,
            bbox=BoundingBox(*(item / 1000.0 for item in bbox_values)),
            confidence=float(value.get("confidence", 0.0)),
            object_type=str(value.get("object_type", "person")),
            description=str(value.get("description", "")),
            action=str(value.get("action", "")),
            visible=bool(value.get("visible", True)),
            foot=foot,
        )


@dataclass(frozen=True, slots=True)
class Evidence:
    time_s: float
    observation: str


@dataclass(frozen=True, slots=True)
class Event:
    event_id: str
    label: BehaviorLabel
    target_id: str
    target_type: str
    target_description: str
    zone_id: str
    start_s: float
    end_s: float
    confidence: float
    reasoning_summary: str
    evidence: tuple[Evidence, ...]
    thresholds: Mapping[str, float | int]
    needs_review: bool = False
    label_source: str = "rule_engine"
    state: EventState = EventState.CONFIRMED

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["label"] = self.label.value
        value["label_zh"] = self.label.chinese
        value["state"] = self.state.value
        return value


@dataclass(frozen=True, slots=True)
class ModelRequest:
    request_id: str
    task_type: str
    prompt: str
    images: tuple[str, ...]
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ModelResponse:
    request_id: str
    provider: str
    model: str
    content: Mapping[str, Any]
    latency_seconds: float
    attempts: int
    upstream_request_id: str | None = None


@dataclass(frozen=True, slots=True)
class VideoInfo:
    path: Path | str
    duration_seconds: float
    width: int
    height: int
    fps: float
    frame_count: int | None


@dataclass(frozen=True, slots=True)
class QualityIssue:
    code: str
    message: str
    sample_id: str | None = None
    severity: str = "error"
