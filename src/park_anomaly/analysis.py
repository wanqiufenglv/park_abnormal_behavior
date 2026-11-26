"""VLM observation parsing and deterministic temporal behavior rules."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from collections import defaultdict, deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from park_anomaly.config import BehaviorThresholds, CameraConfig, ZoneConfig
from park_anomaly.domain import BehaviorLabel, Evidence, Event, Point, TargetObservation

PATH_LABELS = {
    "越界": BehaviorLabel.BOUNDARY_CROSSING,
    "boundary_crossing": BehaviorLabel.BOUNDARY_CROSSING,
    "徘徊": BehaviorLabel.LOITERING,
    "loitering": BehaviorLabel.LOITERING,
    "逗留": BehaviorLabel.PROLONGED_STAY,
    "prolonged_stay": BehaviorLabel.PROLONGED_STAY,
}


def label_from_parent(source: Path | str | int) -> BehaviorLabel | None:
    """Return a known preclassification from a file's immediate parent directory."""
    if not isinstance(source, Path):
        return None
    return PATH_LABELS.get(source.parent.name.strip().lower())


@dataclass(slots=True)
class _TrackPoint:
    timestamp: float
    point: Point
    confidence: float
    object_type: str
    description: str
    action: str


@dataclass(slots=True)
class _BoundaryMemory:
    previous_inside: bool | None = None
    candidate_start: float | None = None
    hits: int = 0
    confirmed: bool = False


def point_in_polygon(point: Point, polygon: Sequence[tuple[float, float]]) -> bool:
    """Return whether a normalized point lies inside a polygon."""
    inside = False
    j = len(polygon) - 1
    for index, current in enumerate(polygon):
        xi, yi = current
        xj, yj = polygon[j]
        crosses = (yi > point.y) != (yj > point.y)
        if crosses:
            boundary_x = (xj - xi) * (point.y - yi) / ((yj - yi) or 1e-12) + xi
            if point.x < boundary_x:
                inside = not inside
        j = index
    return inside


def build_frame_prompt(
    camera: CameraConfig,
    timestamp: float,
    context_timestamps: Sequence[float] = (),
    previous_observations: Sequence[Mapping[str, Any]] = (),
) -> str:
    """Build a strict, evidence-only observation prompt for one sampled frame."""
    zones = [
        {
            "zone_id": zone.zone_id,
            "kind": zone.kind,
            "points": zone.points,
            "behaviors": zone.behaviors,
        }
        for zone in camera.zones
    ]
    context = [round(item, 3) for item in context_timestamps]
    return (
        "你是园区监控画面观察器，只报告可见事实，不判断身份、意图或危险性。"
        f"当前视频时间为 {timestamp:.3f} 秒，区域配置为："
        f"{json.dumps(zones, ensure_ascii=False)}。"
        f"输入图片按时间顺序排列，对应时间为 {context}，最后一张是当前帧。"
        "上一时刻的目标摘要为："
        f"{json.dumps(list(previous_observations), ensure_ascii=False)}。"
        "识别画面中的人员、车辆或与事件相关的可跟踪物体，跨帧尽量保持 target_id 稳定。"
        "只输出严格 JSON："
        '{"observations":[{"target_id":"person_1","object_type":"person",'
        '"description":"画面左侧穿深色上衣的人员",'
        '"bbox":[x1,y1,x2,y2],'
        '"foot_point":[x,y],"confidence":0.0,"visible":true,"action":"可见动作"}]}。'
        "bbox 和 foot_point 必须使用 Qwen3-VL 的 0..1000 整数坐标范围；"
        "无人时 observations 为空数组，不添加 Markdown。"
    )


def parse_observations(
    payload: Mapping[str, Any], timestamp: float
) -> tuple[TargetObservation, ...]:
    """Validate a model payload and return usable person observations."""
    raw_items = payload.get("observations", ())
    if not isinstance(raw_items, list):
        raise ValueError("model response observations must be a list")
    observations: list[TargetObservation] = []
    for raw in raw_items:
        if not isinstance(raw, Mapping):
            raise ValueError("each observation must be an object")
        observation = TargetObservation.from_mapping(raw, timestamp)
        if observation.visible and observation.confidence >= 0.2:
            observations.append(observation)
    return tuple(observations)


class BehaviorEngine:
    """Stateful, timestamp-driven detector for the three configured behaviors."""

    def __init__(
        self,
        thresholds: BehaviorThresholds,
        camera: CameraConfig,
        expected_interval_seconds: float = 1.0,
    ) -> None:
        self.thresholds = thresholds
        self.camera = camera
        self.expected_interval_seconds = expected_interval_seconds
        self._histories: dict[tuple[str, str], deque[_TrackPoint]] = defaultdict(deque)
        self._boundaries: dict[tuple[str, str], _BoundaryMemory] = defaultdict(
            _BoundaryMemory
        )
        self._emitted: set[tuple[str, str, str]] = set()
        self._last_inside: dict[tuple[str, str], float] = {}

    def update(self, observations: Iterable[TargetObservation]) -> tuple[Event, ...]:
        """Consume one timestamp batch in order and return newly confirmed events."""
        events: list[Event] = []
        for observation in observations:
            for zone in self.camera.zones:
                inside = self._is_inside(observation.location, zone)
                if BehaviorLabel.BOUNDARY_CROSSING.value in zone.behaviors:
                    event = self._update_boundary(observation, zone, inside)
                    if event is not None:
                        events.append(event)
                if zone.kind != "polygon":
                    continue
                key = (observation.target_id, zone.zone_id)
                if inside:
                    self._last_inside[key] = observation.timestamp
                    self._histories[key].append(
                        _TrackPoint(
                            observation.timestamp,
                            observation.location,
                            observation.confidence,
                            observation.object_type,
                            observation.description,
                            observation.action,
                        )
                    )
                    self._prune(key, observation.timestamp)
                    events.extend(self._update_temporal(observation, zone))
                else:
                    self._expire_if_missing(key, observation.timestamp)
        return tuple(events)

    def build_preclassified_event(
        self, label: BehaviorLabel, duration_seconds: float
    ) -> Event | None:
        """Describe the most likely target in an already classified short clip."""
        histories: dict[str, Sequence[_TrackPoint]] = {}
        for (target_id, _), history in self._histories.items():
            if len(history) > len(histories.get(target_id, ())):
                histories[target_id] = tuple(history)
        if not histories:
            return None
        target_id, points = max(
            histories.items(), key=lambda item: _preclassified_score(label, item[1])
        )
        first = points[0]
        middle = points[len(points) // 2]
        last = points[-1]
        description = next(
            (item.description for item in reversed(points) if item.description.strip()),
            f"编号为 {target_id} 的{last.object_type}",
        )
        summaries = {
            BehaviorLabel.BOUNDARY_CROSSING: "该目标在片段中发生了与越界标注相符的位置移动。",
            BehaviorLabel.LOITERING: "该目标在片段中持续可见，并表现出与徘徊标注相符的移动。",
            BehaviorLabel.PROLONGED_STAY: "该目标在片段中持续位于局部区域，与逗留标注相符。",
        }
        evidence = (
            Evidence(first.timestamp, first.action or "片段开始阶段目标可见"),
            Evidence(middle.timestamp, middle.action or "片段中段目标持续可见"),
            Evidence(last.timestamp, last.action or "片段结束阶段目标仍可见"),
        )
        return self._event(
            label,
            target_id,
            last.object_type,
            description,
            "preclassified_input",
            0.0,
            max(duration_seconds, last.timestamp),
            statistics.fmean(item.confidence for item in points),
            summaries[label],
            evidence,
            {"preclassified_input": 1, "observed_frames": len(points)},
            label_source="parent_directory",
        )

    def _is_inside(self, point: Point, zone: ZoneConfig) -> bool:
        if zone.kind == "polygon":
            return point_in_polygon(point, zone.points)
        (x1, y1), (x2, y2) = zone.points[:2]
        signed = (x2 - x1) * (point.y - y1) - (y2 - y1) * (point.x - x1)
        return signed > self.thresholds.boundary_hysteresis_ratio

    def _update_boundary(
        self, observation: TargetObservation, zone: ZoneConfig, inside: bool
    ) -> Event | None:
        key = (observation.target_id, zone.zone_id)
        memory = self._boundaries[key]
        if memory.previous_inside is None:
            memory.previous_inside = inside
            return None
        if not inside:
            memory.previous_inside = False
            memory.candidate_start = None
            memory.hits = 0
            memory.confirmed = False
            return None
        if memory.previous_inside is False:
            memory.candidate_start = observation.timestamp
            memory.hits = 1
        elif memory.candidate_start is not None:
            memory.hits += 1
        memory.previous_inside = True
        if memory.candidate_start is None or memory.confirmed:
            return None
        duration = observation.timestamp - memory.candidate_start
        if (
            duration < self.thresholds.boundary_seconds
            or memory.hits < self.thresholds.boundary_min_observations
        ):
            return None
        memory.confirmed = True
        return self._event(
            BehaviorLabel.BOUNDARY_CROSSING,
            observation.target_id,
            observation.object_type,
            observation.description,
            zone.zone_id,
            memory.candidate_start,
            observation.timestamp,
            observation.confidence,
            "目标由允许侧进入禁止区域，并持续达到越界确认阈值。",
            (
                Evidence(memory.candidate_start, f"进入区域 {zone.zone_id}"),
                Evidence(observation.timestamp, f"连续命中 {memory.hits} 次并完成确认"),
            ),
            {
                "duration_s": self.thresholds.boundary_seconds,
                "min_observations": self.thresholds.boundary_min_observations,
            },
        )

    def _update_temporal(
        self, observation: TargetObservation, zone: ZoneConfig
    ) -> list[Event]:
        key = (observation.target_id, zone.zone_id)
        events: list[Event] = []
        if BehaviorLabel.LOITERING.value in zone.behaviors:
            event = self._detect_loitering(key, zone)
            if event is not None:
                events.append(event)
        if BehaviorLabel.PROLONGED_STAY.value in zone.behaviors:
            event = self._detect_stay(key, zone)
            if event is not None:
                events.append(event)
        return events

    def _detect_loitering(
        self, key: tuple[str, str], zone: ZoneConfig
    ) -> Event | None:
        emitted_key = (*key, BehaviorLabel.LOITERING.value)
        if emitted_key in self._emitted:
            return None
        points = self._window(key, self.thresholds.loitering_window_seconds)
        if not self._window_ready(
            points,
            self.thresholds.loitering_window_seconds,
            self.thresholds.loitering_presence_ratio,
        ):
            return None
        direction_changes = _direction_changes(points)
        path_length, displacement = _path_and_displacement(points)
        ratio = path_length / max(displacement, 1e-6)
        revisit_count = _maximum_revisit_count(points)
        movement_evidence = (
            direction_changes >= self.thresholds.loitering_direction_changes
            and ratio >= self.thresholds.loitering_path_displacement_ratio
        ) or revisit_count >= self.thresholds.loitering_revisit_count
        if not movement_evidence:
            return None
        self._emitted.add(emitted_key)
        confidence = statistics.fmean(item.confidence for item in points)
        return self._event(
            BehaviorLabel.LOITERING,
            key[0],
            points[-1].object_type,
            points[-1].description,
            zone.zone_id,
            points[0].timestamp,
            points[-1].timestamp,
            confidence,
            "目标在监测区持续出现并反复移动，达到徘徊时长与运动条件。",
            _key_evidence(points, f"方向改变 {direction_changes} 次，重复访问 {revisit_count} 次"),
            {
                "window_s": self.thresholds.loitering_window_seconds,
                "presence_ratio": self.thresholds.loitering_presence_ratio,
                "direction_changes": direction_changes,
                "path_displacement_ratio": round(ratio, 4),
                "revisit_count": revisit_count,
            },
        )

    def _detect_stay(self, key: tuple[str, str], zone: ZoneConfig) -> Event | None:
        emitted_key = (*key, BehaviorLabel.PROLONGED_STAY.value)
        if emitted_key in self._emitted:
            return None
        points = self._window(key, self.thresholds.stay_window_seconds)
        if not self._window_ready(
            points,
            self.thresholds.stay_window_seconds,
            self.thresholds.stay_presence_ratio,
        ):
            return None
        diameter = _bounding_diameter(points)
        median_speed = _median_speed(points)
        if (
            diameter > self.thresholds.stay_max_diameter_ratio
            or median_speed > self.thresholds.stay_max_speed_ratio_per_second
        ):
            return None
        self._emitted.add(emitted_key)
        confidence = statistics.fmean(item.confidence for item in points)
        loitering_key = (*key, BehaviorLabel.LOITERING.value)
        conflict = loitering_key in self._emitted
        return self._event(
            BehaviorLabel.PROLONGED_STAY,
            key[0],
            points[-1].object_type,
            points[-1].description,
            zone.zone_id,
            points[0].timestamp,
            points[-1].timestamp,
            confidence,
            "目标在监测区长时间、小范围、低速活动，达到逗留条件。",
            _key_evidence(
                points, f"活动直径 {diameter:.4f}，中位速度 {median_speed:.4f}/秒"
            ),
            {
                "window_s": self.thresholds.stay_window_seconds,
                "presence_ratio": self.thresholds.stay_presence_ratio,
                "diameter_ratio": round(diameter, 4),
                "median_speed_ratio_per_second": round(median_speed, 4),
            },
            needs_review=conflict,
        )

    def _window(self, key: tuple[str, str], seconds: float) -> list[_TrackPoint]:
        history = self._histories[key]
        if not history:
            return []
        cutoff = history[-1].timestamp - seconds
        return [item for item in history if item.timestamp >= cutoff - 1e-6]

    def _window_ready(
        self, points: Sequence[_TrackPoint], seconds: float, required_ratio: float
    ) -> bool:
        if len(points) < 2 or points[-1].timestamp - points[0].timestamp < seconds - 1e-3:
            return False
        covered = self.expected_interval_seconds
        covered += sum(
            min(
                current.timestamp - previous.timestamp,
                self.expected_interval_seconds * 1.5,
            )
            for previous, current in zip(points, points[1:])
        )
        return min(1.0, covered / seconds) >= required_ratio

    def _prune(self, key: tuple[str, str], now: float) -> None:
        maximum = max(
            self.thresholds.loitering_window_seconds,
            self.thresholds.stay_window_seconds,
        )
        history = self._histories[key]
        while history and history[0].timestamp < now - maximum - self.expected_interval_seconds:
            history.popleft()

    def _expire_if_missing(self, key: tuple[str, str], now: float) -> None:
        last = self._last_inside.get(key)
        if last is None or now - last <= self.thresholds.missing_tolerance_seconds:
            return
        self._histories.pop(key, None)
        self._last_inside.pop(key, None)
        self._emitted = {item for item in self._emitted if item[:2] != key}

    def _event(
        self,
        label: BehaviorLabel,
        target_id: str,
        target_type: str,
        target_description: str,
        zone_id: str,
        start_s: float,
        end_s: float,
        confidence: float,
        summary: str,
        evidence: tuple[Evidence, ...],
        thresholds: Mapping[str, float | int],
        needs_review: bool = False,
        label_source: str = "rule_engine",
    ) -> Event:
        raw_id = f"{target_id}|{zone_id}|{label.value}|{start_s:.3f}"
        event_id = hashlib.sha256(raw_id.encode()).hexdigest()[:20]
        return Event(
            event_id=event_id,
            label=label,
            target_id=target_id,
            target_type=target_type,
            target_description=target_description or f"编号为 {target_id} 的{target_type}",
            zone_id=zone_id,
            start_s=start_s,
            end_s=end_s,
            confidence=max(0.0, min(1.0, confidence)),
            reasoning_summary=summary,
            evidence=evidence,
            thresholds=thresholds,
            needs_review=needs_review,
            label_source=label_source,
        )

    def snapshot(self) -> dict[str, Any]:
        """Serialize temporal state for a checkpoint transaction."""
        return {
            "histories": {
                _join_key(key): [
                    {
                        "timestamp": item.timestamp,
                        "point": asdict(item.point),
                        "confidence": item.confidence,
                        "object_type": item.object_type,
                        "description": item.description,
                        "action": item.action,
                    }
                    for item in values
                ]
                for key, values in self._histories.items()
            },
            "boundaries": {
                _join_key(key): asdict(value) for key, value in self._boundaries.items()
            },
            "emitted": [list(item) for item in sorted(self._emitted)],
            "last_inside": {_join_key(key): value for key, value in self._last_inside.items()},
        }

    def restore(self, value: Mapping[str, Any]) -> None:
        """Restore a previously serialized checkpoint state."""
        self._histories.clear()
        for raw_key, items in value.get("histories", {}).items():
            key = _split_key(raw_key)
            self._histories[key] = deque(
                _TrackPoint(
                    timestamp=float(item["timestamp"]),
                    point=Point(float(item["point"]["x"]), float(item["point"]["y"])),
                    confidence=float(item["confidence"]),
                    object_type=str(item.get("object_type", "person")),
                    description=str(item.get("description", "")),
                    action=str(item.get("action", "")),
                )
                for item in items
            )
        self._boundaries.clear()
        for raw_key, item in value.get("boundaries", {}).items():
            self._boundaries[_split_key(raw_key)] = _BoundaryMemory(**item)
        self._emitted = {tuple(item) for item in value.get("emitted", ())}
        self._last_inside = {
            _split_key(raw_key): float(item)
            for raw_key, item in value.get("last_inside", {}).items()
        }


def _join_key(key: tuple[str, str]) -> str:
    return json.dumps(key, ensure_ascii=False, separators=(",", ":"))


def _split_key(value: str) -> tuple[str, str]:
    items = json.loads(value)
    return str(items[0]), str(items[1])


def _path_and_displacement(points: Sequence[_TrackPoint]) -> tuple[float, float]:
    path = sum(
        math.dist((left.point.x, left.point.y), (right.point.x, right.point.y))
        for left, right in zip(points, points[1:])
    )
    displacement = math.dist(
        (points[0].point.x, points[0].point.y),
        (points[-1].point.x, points[-1].point.y),
    )
    return path, displacement


def _direction_changes(points: Sequence[_TrackPoint]) -> int:
    vectors: list[tuple[float, float]] = []
    for left, right in zip(points, points[1:]):
        vector = (right.point.x - left.point.x, right.point.y - left.point.y)
        if math.hypot(*vector) >= 0.003:
            vectors.append(vector)
    changes = 0
    for left, right in zip(vectors, vectors[1:]):
        denominator = math.hypot(*left) * math.hypot(*right)
        if denominator and (left[0] * right[0] + left[1] * right[1]) / denominator < 0.5:
            changes += 1
    return changes


def _maximum_revisit_count(points: Sequence[_TrackPoint], grid: float = 0.05) -> int:
    visits: dict[tuple[int, int], int] = defaultdict(int)
    previous: tuple[int, int] | None = None
    for item in points:
        cell = (int(item.point.x / grid), int(item.point.y / grid))
        if cell != previous:
            visits[cell] += 1
            previous = cell
    return max(visits.values(), default=0)


def _bounding_diameter(points: Sequence[_TrackPoint]) -> float:
    xs = [item.point.x for item in points]
    ys = [item.point.y for item in points]
    return math.hypot(max(xs) - min(xs), max(ys) - min(ys))


def _median_speed(points: Sequence[_TrackPoint]) -> float:
    speeds = []
    for left, right in zip(points, points[1:]):
        elapsed = right.timestamp - left.timestamp
        if elapsed > 0:
            speeds.append(
                math.dist((left.point.x, left.point.y), (right.point.x, right.point.y))
                / elapsed
            )
    return statistics.median(speeds) if speeds else 0.0


def _key_evidence(
    points: Sequence[_TrackPoint], final_observation: str
) -> tuple[Evidence, ...]:
    middle = points[len(points) // 2]
    return (
        Evidence(points[0].timestamp, "进入并持续出现在监测区域"),
        Evidence(middle.timestamp, middle.action or "区域内持续可见"),
        Evidence(points[-1].timestamp, final_observation),
    )


def _preclassified_score(
    label: BehaviorLabel, points: Sequence[_TrackPoint]
) -> tuple[float, float, int]:
    path_length, displacement = _path_and_displacement(points)
    average_confidence = statistics.fmean(item.confidence for item in points)
    coverage = len(points)
    if label is BehaviorLabel.BOUNDARY_CROSSING:
        behavior_score = displacement
    elif label is BehaviorLabel.LOITERING:
        behavior_score = path_length + 0.05 * _direction_changes(points)
    else:
        behavior_score = -_bounding_diameter(points) - _median_speed(points)
    return coverage + behavior_score, average_confidence, coverage
