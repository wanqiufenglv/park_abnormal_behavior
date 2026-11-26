"""Idempotent ShareGPT JSONL and trace-manifest output."""

from __future__ import annotations

import hashlib
import json
import os
import threading
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

from park_anomaly.compat import UTC
from park_anomaly.domain import BehaviorLabel, Event
from park_anomaly.video import sha256_file

ROUTE_FILENAMES = {
    BehaviorLabel.BOUNDARY_CROSSING: "boundary_crossing_sharegpt.jsonl",
    BehaviorLabel.LOITERING: "loitering_sharegpt.jsonl",
    BehaviorLabel.PROLONGED_STAY: "prolonged_stay_sharegpt.jsonl",
}

DATASET_INFO = {
    f"park_anomaly_{label.value}": {
        "file_name": filename,
        "formatting": "sharegpt",
        "columns": {"messages": "conversations", "videos": "videos"},
        "tags": {
            "role_tag": "from",
            "content_tag": "value",
            "user_tag": "human",
            "assistant_tag": "gpt",
        },
    }
    for label, filename in ROUTE_FILENAMES.items()
}


def stable_event_id(source_sha256: str, camera_id: str, event: Event) -> str:
    """Generate an idempotent ID from stable, non-secret event fields."""
    raw = (
        f"{source_sha256}|{camera_id}|{event.zone_id}|{event.target_id}|"
        f"{event.label.value}|{event.start_s:.3f}"
    )
    return f"evt_{hashlib.sha256(raw.encode('utf-8')).hexdigest()[:24]}"


def build_sharegpt_record(
    *,
    stable_id: str,
    event: Event,
    clip_relative_path: str,
    source_sha256: str,
    source_video_name: str,
    camera_id: str,
    clip_start_s: float,
    clip_end_s: float,
    trace_ids: list[str],
    config_fingerprint: str,
    prompt_version: str,
) -> dict[str, Any]:
    """Build one LLaMA-Factory ShareGPT video training sample."""
    target = event.target_description.strip() or f"编号为 {event.target_id} 的目标"
    evidence_text = "；".join(item.observation for item in event.evidence)
    assistant = (
        f"异常对象：{target}；异常行为：{event.label.chinese}。"
        f"{event.reasoning_summary} 判读依据：{evidence_text}。"
    )
    return {
        "id": stable_id,
        "label": event.label.value,
        "label_zh": event.label.chinese,
        "conversations": [
            {
                "from": "human",
                "value": (
                    "<video>\n请用自然语言说明图中哪个人、车辆或物体出现了异常行为，"
                    "并指出异常行为类型。"
                ),
            },
            {"from": "gpt", "value": assistant},
        ],
        "videos": [clip_relative_path.replace("\\", "/")],
        "metadata": {
            "schema_version": "1.0",
            "source_video_id": f"sha256:{source_sha256}",
            "source_video_name": source_video_name,
            "camera_id": camera_id,
            "zone_id": event.zone_id,
            "target_id": event.target_id,
            "target_type": event.target_type,
            "target_description": target,
            "label": event.label.value,
            "label_zh": event.label.chinese,
            "confidence": round(event.confidence, 4),
            "reasoning_summary": event.reasoning_summary,
            "evidence": [
                {"time_s": round(item.time_s, 3), "observation": item.observation}
                for item in event.evidence
            ],
            "thresholds": dict(event.thresholds),
            "needs_review": event.needs_review,
            "label_source": event.label_source,
            "clip_start_s": round(clip_start_s, 3),
            "clip_end_s": round(clip_end_s, 3),
            "event_start_s": round(event.start_s, 3),
            "event_end_s": round(event.end_s, 3),
            "model_trace_ids": trace_ids,
            "config_fingerprint": f"sha256:{config_fingerprint}",
            "prompt_version": prompt_version,
            "created_at": datetime.now(UTC).isoformat(),
        },
    }


class JsonlSink:
    """Write per-event atomic segments, then materialize deterministic JSONL."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.segments = self.root / ".segments"
        self.clips = self.root / "clips"
        self.root.mkdir(parents=True, exist_ok=True)
        self.segments.mkdir(parents=True, exist_ok=True)
        self.clips.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        dataset_info = self.root / "dataset_info.json"
        _atomic_json(dataset_info, DATASET_INFO)

    def write_event(self, record: Mapping[str, Any], clip_path: Path) -> Path:
        """Commit a stable event segment and append a trace manifest record."""
        stable_id = str(record["id"])
        segment = self.segments / f"{stable_id}.json"
        with self._lock:
            if not segment.exists():
                _atomic_json(segment, record)
                self._append_sidecar(
                    "manifest.jsonl",
                    {
                        "id": stable_id,
                        "kind": "event_clip",
                        "relative_path": clip_path.relative_to(self.root).as_posix(),
                        "sha256": sha256_file(clip_path),
                        "bytes": clip_path.stat().st_size,
                        "source_video_id": record["metadata"]["source_video_id"],
                        "clip_start_s": record["metadata"]["clip_start_s"],
                        "clip_end_s": record["metadata"]["clip_end_s"],
                    },
                )
        return segment

    def write_review(self, payload: Mapping[str, Any]) -> None:
        with self._lock:
            self._append_sidecar("review.jsonl", payload)

    def write_failure(self, payload: Mapping[str, Any]) -> None:
        with self._lock:
            self._append_sidecar("failures.jsonl", payload)

    def materialize(self) -> dict[str, Path]:
        """Atomically route committed segments to three behavior JSONL files."""
        destinations = {
            label: self.root / filename for label, filename in ROUTE_FILENAMES.items()
        }
        temporary = {
            label: path.with_name(f".{path.name}.partial")
            for label, path in destinations.items()
        }
        with self._lock, ExitStack() as stack:
            handles = {
                label: stack.enter_context(path.open("w", encoding="utf-8", newline="\n"))
                for label, path in temporary.items()
            }
            for segment in sorted(self.segments.glob("evt_*.json")):
                value = json.loads(segment.read_text(encoding="utf-8"))
                label = BehaviorLabel(str(value["label"]))
                handles[label].write(
                    json.dumps(value, ensure_ascii=False, separators=(",", ":"))
                )
                handles[label].write("\n")
            for handle in handles.values():
                handle.flush()
                os.fsync(handle.fileno())
        for label, path in destinations.items():
            os.replace(temporary[label], path)
        return {label.value: path for label, path in destinations.items()}

    def _append_sidecar(self, filename: str, payload: Mapping[str, Any]) -> None:
        path = self.root / filename
        with path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
            handle.write("\n")
            handle.flush()


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.partial")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
